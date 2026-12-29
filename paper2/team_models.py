"""The four paper models on one common split, translated into one common signal: p_high_vol.

Why this file: in Git, the four papers use four different data splits, so their outputs cannot be combined.
Here each model is run again with its owner's method and settings, but on the same days, coins and seeds.

    Paper 1 (Fabre)  : Gaussian HMM on 4 coins + macro data      -> paper1_signal
    Paper 2 (Mainak) : clustering on six volatilities            -> paper2_signal
    Paper 3 (Betty)  : known-information forecaster              -> paper3_signal
    Paper 4 (Elsa)   : two-state GWN-HMM on log returns          -> paper4_signal

Common language: p_high_vol = the model's probability (0 to 1) that the coin is in a high-volatility regime,
                 p_bull     = its probability of a positive return (Papers 1 and 4 only).
Every signal for day t uses only data up to day t.
"""

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from scipy.stats import norm
from sklearn.decomposition import PCA
from sklearn.preprocessing import RobustScaler


def training_days(sets, gap_days):
    """Training days, without those closer than gap_days to a validation or test day."""
    held_out = (sets != "train").astype(float)
    near = held_out.rolling(2 * gap_days + 1, center=True, min_periods=1).max() > 0
    return (sets == "train") & ~near


# ---------------------------------------------------------------------------
# Paper 1 (Fabre): Gaussian HMM on four coins and macro data
# From 4coins_FRED_HMM_v3_Annotated.ipynb: 11 features per coin, 6 macro series, RobustScaler, PCA 90%, K = 4.
# ---------------------------------------------------------------------------

P1_STATES = 4                                   # his final K (version 3, 29 Dec)
P1_RESTARTS = 10
MACRO = ["UNRATE", "FEDFUNDS", "T10Y2Y", "DCOILWTICO", "DEXUSEU", "VIXCLS"]


def paper1_features(close, volume, market_cap, fred):
    """His features. close, volume, market_cap: one column per coin, one row per calendar day."""
    out, days = {}, close.index
    enough = lambda w: max(2, int(np.ceil(0.8 * w)))
    for coin in close.columns:
        p, v, m = close[coin], volume[coin], market_cap[coin]
        r = p.pct_change(fill_method=None)
        out[f"{coin}_return"] = r
        for w in (7, 21, 63):
            out[f"{coin}_vol_{w}d"] = r.rolling(w, min_periods=enough(w)).std() * np.sqrt(365)
            out[f"{coin}_momentum_{w}d"] = p.pct_change(w, fill_method=None)
        out[f"{coin}_drawdown_126d"] = p / p.rolling(126, min_periods=enough(126)).max() - 1
        out[f"{coin}_log_volume"] = np.log(v)
        out[f"{coin}_volume_ratio_30d"] = v / v.rolling(30, min_periods=enough(30)).mean()
        out[f"{coin}_cap_change_7d"] = m.pct_change(7, fill_method=None)
    for name in MACRO:                          # monthly series 45 days late, daily series 1 day late, then carried forward
        s = fred[name].dropna()
        s.index = s.index + pd.Timedelta(days=45 if name in ("UNRATE", "FEDFUNDS") else 1)
        out[name] = s.reindex(s.index.union(days)).ffill().reindex(days)
    return pd.DataFrame(out).replace([np.inf, -np.inf], np.nan).dropna()


class StableHMM(GaussianHMM):
    """His HMM: the covariances are kept well conditioned at every step."""

    def _do_mstep(self, stats):
        super()._do_mstep(stats)
        fixed = []
        for c in self.covars_:
            values, vectors = np.linalg.eigh((c + c.T) / 2)
            fixed.append((vectors * np.maximum(values, max(1e-4, values.max() / 1e7))) @ vectors.T)
        self.covars_ = np.asarray(fixed)


def _filter(model, x, lengths):
    """State probabilities per day, using only this day and earlier days of the same block."""
    log_density, start, out = model._compute_log_likelihood(x), 0, np.empty((len(x), model.n_components))
    for length in lengths:
        prior = model.startprob_
        for i in range(start, start + length):
            joint = prior * np.exp(log_density[i] - log_density[i].max())
            out[i] = joint / joint.sum() if joint.sum() > 0 else prior
            prior = out[i] @ model.transmat_
        start += length
    return out


def _runs(days, group):
    """Lengths of the stretches of consecutive days that belong to the same group."""
    new = np.r_[True, (np.diff(days.values) != np.timedelta64(1, "D")) | (group[1:] != group[:-1])]
    return np.diff(np.r_[np.flatnonzero(new), len(days)])


def paper1_signal(features, market_return, split, seed_column, gap_days=30, restarts=P1_RESTARTS):
    """One market-wide model per seed, so all coins get the same signal. Returns p_high_vol and p_bull per day."""
    x = features.loc[features.index.intersection(split.index)]
    sets = split.loc[x.index, seed_column].to_numpy()
    train = training_days(split[seed_column], gap_days).reindex(x.index).to_numpy()
    scaler = RobustScaler().fit(x[train])
    pca = PCA(n_components=0.90, svd_solver="full").fit(scaler.transform(x[train]))
    z = pca.transform(scaler.transform(x))
    d, train_runs, best = z.shape[1], _runs(x.index[train], sets[train]), None
    for restart in range(restarts):
        model = StableHMM(P1_STATES, covariance_type="full", n_iter=300, tol=1e-3, min_covar=1e-2, random_state=42 + restart,
                          implementation="scaling", covars_prior=np.eye(d) * 0.1, covars_weight=d + 2,
                          transmat_prior=1.1, startprob_prior=1.1)
        try:
            fit_quality = model.fit(z[train], lengths=train_runs).score(z[train], lengths=train_runs)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            continue
        if np.isfinite(fit_quality) and (best is None or fit_quality > best[0]):
            best = (fit_quality, model)
    if best is None:
        raise RuntimeError("Paper 1: no HMM run converged")
    states = _filter(best[1], z, _runs(x.index, sets))

    # Translate the states with the training days (team plan, 29 Dec): a state is "high volatility" if most of its training
    # days had above-median 21-day market volatility; p_bull uses the share of its training days with a positive return.
    volatile = market_return.rolling(21, min_periods=17).std().reindex(x.index)
    state = states[train].argmax(axis=1)
    table = pd.DataFrame({"volatile": (volatile[train] > volatile[train].median()).to_numpy(),
                          "up": (market_return.reindex(x.index)[train] > 0).to_numpy()}).groupby(state).mean()
    table = table.reindex(range(P1_STATES)).fillna(0.5)
    p_high = states[:, (table["volatile"] > 0.5).to_numpy()].sum(axis=1).clip(0, 1)
    return pd.DataFrame({"p_high_vol": p_high, "p_bull": states @ table["up"].to_numpy()}, index=x.index), table


# ---------------------------------------------------------------------------
# Paper 2 (Mainak): PCA and Ward clustering on six volatilities
# From paper2_analysis.ipynb, section 10 ("Paper 2 volatility only"). Uses the Paper 2 files in this folder.
# ---------------------------------------------------------------------------

def paper2_features(close, partner, market):
    """21-day volatilities of the coin, its partner coin and the four market series, on stock-market days."""
    from data_prep import align, to_returns
    from features import rolling_features
    prices = align(pd.concat([close.rename("COIN"), partner.rename("PARTNER"), market], axis=1, sort=True), "SPX")
    features, extra = rolling_features(to_returns(prices, ["US10Y"]), 21, "adapted")
    return features[[c for c in features if c.startswith("logvol_")]], extra["avg_logvol"]


def paper2_signal(features, average_vol, split, seed_column, gap_days=30):
    """p_high_vol after the 5-day rule; weekends and holidays keep the last value."""
    from model import CovClusterModel, smooth
    days = features.index.intersection(split.index[training_days(split[seed_column], gap_days)])
    model = CovClusterModel(3, 2).fit(features.loc[days], average_vol.loc[days])
    p = pd.Series(model.predict_proba(features), index=features.index)
    high = smooth(p, 5)[1] == "high_vol"
    return p.where(high == (p > 0.5), 1 - p).reindex(split.index).ffill(limit=5)


# ---------------------------------------------------------------------------
# Paper 3 (Betty): known-information forecaster
# From label_regimes.py and forecaster.py (variant "unconditional"): Low / High / Distress for tomorrow.
# ---------------------------------------------------------------------------

def _zones(p_vol, p_distress):
    """0 Low, 1 High, 2 Distress, -1 buffer zone (keeps the previous regime)."""
    z = np.full(p_vol.shape, -1)
    z[p_vol < 0.3] = 0
    z[(p_vol > 0.4) & (p_vol <= 0.6)] = 1
    z[p_distress > 0.85] = 2
    return z


def paper3_signal(close, split, seed_column, gap_days=33):
    """p_high_vol = P(High or Distress tomorrow) = 1 - P(Low tomorrow)."""
    r = np.log(close).diff()
    vol = r.rolling(30, min_periods=15).std() * np.sqrt(365)
    ok = r.notna() & vol.notna() & (r.rolling(29).count() == 29)
    train = training_days(split[seed_column], gap_days).reindex(r.index, fill_value=False) & ok
    vols, returns = np.sort(vol[train]), np.sort(r[train])
    rank = lambda values, reference: np.searchsorted(reference, values, side="right") / len(reference)

    days = r.index[ok]
    p_vol, p_return = rank(vol[days], vols), rank(r[days], returns)
    today, previous = [], None
    for zone, share in zip(_zones(p_vol, (p_vol + 1 - p_return) / 2), p_vol):
        previous = zone if zone >= 0 else previous if previous is not None else int(share > 0.5)
        today.append(previous)

    # Tomorrow's volatility uses 29 known returns and one unknown return: try every training return for it.
    candidates, history = r[train].to_numpy(), r.to_numpy()
    rank_candidates, p_low = rank(candidates, returns), []
    for position, regime in zip(r.index.get_indexer(days), today):
        known = history[position - 28:position + 1]
        total, squares = known.sum(), (known ** 2).sum()
        tomorrow = np.sqrt(np.maximum((squares + candidates ** 2 - (total + candidates) ** 2 / 30) / 29, 0) * 365)
        p = rank(tomorrow, vols)
        zone = _zones(p, (p + 1 - rank_candidates) / 2)
        p_low.append((np.where(zone < 0, regime, zone) == 0).mean())
    return (1 - pd.Series(p_low, index=days)).reindex(split.index)


# ---------------------------------------------------------------------------
# Paper 4 (Elsa): GWN-HMM with two states on log returns
# From hmm_random_split_function.py: EM with 10 random starts, blocks are independent sequences.
# ---------------------------------------------------------------------------

def _forward(density, start, transition):
    filtered, scale = np.empty_like(density), np.empty(density.shape[:2])
    predicted = np.broadcast_to(start, (len(density), len(start)))
    for day in range(density.shape[1]):
        joint = predicted * density[:, day]
        scale[:, day] = joint.sum(axis=1)
        filtered[:, day] = joint / scale[:, day, None]
        predicted = filtered[:, day] @ transition
    return filtered, scale


def _density(y, mean, sd):
    log_density = -0.5 * (np.log(2 * np.pi * sd ** 2) + ((y[:, :, None] - mean) / sd) ** 2)
    shift = log_density.max(axis=2, keepdims=True)
    return np.exp(log_density - shift), shift[:, :, 0]


def _fit_hmm(y, seed, k=2, max_iter=1000, tolerance=1e-4):
    """One run of the EM algorithm from a random start; y has one row per block."""
    rng = np.random.default_rng(seed)
    stay = rng.uniform(0.65, 0.90)
    transition = np.full((k, k), (1 - stay) / (k - 1))
    np.fill_diagonal(transition, stay)
    start, mean, sd, previous = rng.dirichlet(np.ones(k)), rng.choice(y.ravel(), size=k, replace=False), np.full(k, y.std()), -np.inf
    for _ in range(max_iter):
        density, shift = _density(y, mean, sd)
        filtered, scale = _forward(density, start, transition)
        fit_quality = (np.log(scale) + shift).sum()
        if not np.isfinite(fit_quality):
            return None
        if fit_quality - previous < tolerance:
            order = np.argsort(sd)
            return {"quality": fit_quality, "start": start[order], "transition": transition[np.ix_(order, order)],
                    "mean": mean[order], "sd": sd[order]}
        previous, backward, moves = fit_quality, np.ones((len(y), k)), np.zeros((k, k))
        smoothed = np.empty_like(filtered)
        smoothed[:, -1] = filtered[:, -1]
        for day in range(y.shape[1] - 2, -1, -1):
            weighted = density[:, day + 1] * backward / scale[:, day + 1, None]
            moves += transition * (filtered[:, day].T @ weighted)
            backward = weighted @ transition.T
            smoothed[:, day] = filtered[:, day] * backward
        start, transition = smoothed[:, 0].mean(axis=0), moves / moves.sum(axis=1, keepdims=True)
        weights = smoothed.sum(axis=(0, 1))
        mean = np.einsum("btk,bt->k", smoothed, y) / weights
        sd = np.sqrt(np.einsum("btk,btk->k", smoothed, (y[:, :, None] - mean) ** 2) / weights)
        if sd.min() < 1e-6:
            return None
    return None


def paper4_signal(close, split, seed_column, starts=10):
    """p_high_vol = probability of the volatile state, p_bull = probability of a positive return given the states."""
    y = np.log(close).diff().reindex(split.index).fillna(0).to_numpy().reshape(split["block"].nunique(), -1)
    in_train = (split.groupby("block")[seed_column].first() == "train").to_numpy()
    fits = [_fit_hmm(y[in_train], 42 + 1009 * 2 + i) for i in range(1, starts + 1)]
    best = max((f for f in fits if f), key=lambda f: f["quality"])
    filtered, _ = _forward(_density(y, best["mean"], best["sd"])[0], best["start"], best["transition"])
    return pd.DataFrame({"p_high_vol": filtered[:, :, 1].ravel(),
                         "p_bull": (filtered @ norm.cdf(best["mean"] / best["sd"])).ravel()}, index=split.index)
