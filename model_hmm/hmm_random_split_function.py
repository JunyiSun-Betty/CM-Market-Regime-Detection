"""Functions for the HMM experiments with a random block split.

The notebooks hmm_gwn_random_split, hmm_ar1_random_split and hmm_compare_random_split call
these functions, so that both models use the same data, split, estimation and evaluation.

  1. Data and random block split
  2. Estimation (GWN-HMM and AR(1)-HMM)
  3. State probabilities and evaluation
  4. Saving and loading runs
  5. Standard output

A fitted model is a dictionary with the keys model, k, nobs, log_likelihood, start, transition,
mean, ar and sd. States are ordered by ascending standard deviation. For the GWN-HMM the AR(1)
coefficients in ar are zero, so both models share the same evaluation functions.
"""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

import hmm_function as hf

GWN, AR1 = "GWN-HMM", "AR(1)-HMM"
RUN_FOLDERS = {GWN: "hmm_gwn_random_split", AR1: "hmm_ar1_random_split"}
SET_COLORS = {"train": "#9AA5B1", "validation": "#F2A541", "test": "#2A78D6"}
STATE_COLORS = ["#4C9F70", "#F2A541", "#E4572E", "#8A5CD1", "#202020"]


# ---------------------------------------------------------------------------
# 1. Data and random block split
# ---------------------------------------------------------------------------

def load_returns(coins, input_dir, sample_start):
    """Load log returns, their one-day lags and closes; one column per coin, same dates."""
    inputs, check_table, errors = hf.load_model_inputs(coins, input_dir)
    if errors:
        raise ValueError("Model-input checks failed:\n" + "\n".join(errors))
    frames = {coin: frame.set_index("date") for coin, frame in inputs.items()}
    full = pd.DataFrame({coin: frame["log_return"] for coin, frame in frames.items()})
    # The lag is built on the full series, so the first day of a block also has its true lag.
    returns, lags = full.loc[sample_start:], full.shift(1).loc[sample_start:]
    close = pd.DataFrame({coin: frame["close"] for coin, frame in frames.items()}).loc[sample_start:]
    if returns.isna().any().any() or lags.isna().any().any():
        raise ValueError("Some coins have no return or lag at the sample start; choose a later date.")
    return returns, lags, close, check_table


def random_block_split(dates, block_length, shares, seed):
    """Cut dates into consecutive blocks and assign each block randomly to one set.

    shares gives the share of blocks per set, e.g. {"train": 0.6, "validation": 0.2, "test": 0.2}.
    The seed makes the split repeatable. Days after the last complete block are not used.
    Returns one row per day with the columns date, block and set.
    """
    dates = pd.DatetimeIndex(dates)
    n_blocks = len(dates) // block_length
    n_train = round(shares["train"] * n_blocks)
    n_validation = round(shares["validation"] * n_blocks)
    order = np.random.default_rng(seed).permutation(n_blocks)
    block_sets = np.array(["test"] * n_blocks, dtype=object)
    block_sets[order[:n_train]] = "train"
    block_sets[order[n_train:n_train + n_validation]] = "validation"
    block = np.repeat(np.arange(n_blocks), block_length)
    return pd.DataFrame({"date": dates[:len(block)], "block": block + 1, "set": block_sets[block]})


def block_volatility(returns, split):
    """Volatility level of each block: average over the coins, relative to each coin's own level."""
    relative = returns.loc[split["date"]].groupby(split["block"].to_numpy()).std() / returns.std()
    volatility = relative.mean(axis=1)
    return pd.DataFrame({"volatility": volatility, "level": pd.qcut(volatility, 3, labels=["low", "medium", "high"])})


def check_split(split, blocks):
    """Count the blocks of each volatility level per set; every level must appear in every set."""
    if split["date"].duplicated().any() or split.groupby("block")["set"].nunique().ne(1).any():
        raise ValueError("Each day and each block must belong to exactly one set.")
    block_sets = split.drop_duplicates("block").set_index("block")["set"]
    table = pd.crosstab(block_sets, blocks["level"])
    table = table.reindex(index=list(SET_COLORS), columns=["low", "medium", "high"]).fillna(0).astype(int)
    if (table == 0).any().any():
        raise ValueError("A volatility level is missing in one of the sets; choose another split seed.")
    table.insert(0, "blocks", table.sum(axis=1))
    table.insert(1, "days", split["set"].value_counts())
    return table


def plot_split(split, blocks):
    """Volatility of every block over time, colored by set."""
    import matplotlib.pyplot as plt

    info = split.groupby("block").agg(start=("date", "min"), days=("date", "size"), set=("set", "first")).join(blocks)
    figure, axis = plt.subplots(figsize=(14, 3.2))
    for name, color in SET_COLORS.items():
        rows = info[info["set"] == name]
        axis.bar(rows["start"], rows["volatility"], width=rows["days"] * 0.92, align="edge", color=color, label=name)
    axis.set_ylabel("Relative volatility")
    axis.set_title("Random assignment of blocks to the three sets", loc="left", fontsize=11)
    axis.legend(ncol=3, frameon=False, loc="lower right", bbox_to_anchor=(1, 1))
    axis.grid(alpha=0.25, axis="y")
    figure.tight_layout()
    return figure


def set_blocks(series, split, set_name):
    """Values of one coin for all blocks of one set, as an array with one row per block."""
    rows = split[split["set"] == set_name]
    return series.loc[rows["date"]].to_numpy().reshape(rows["block"].nunique(), -1)


# ---------------------------------------------------------------------------
# 2. Estimation
# ---------------------------------------------------------------------------

def _log_density(y, x, coefficients, sd):
    """Gaussian log density of every day in every state; shape (blocks, days, states)."""
    residuals = y[:, :, None] - x @ coefficients.T
    return -0.5 * (np.log(2 * np.pi * sd**2) + (residuals / sd) ** 2)


def _forward(log_density, start, transition):
    """Filtered state probabilities per block and the log-likelihood of each block."""
    n_blocks, n_days, k = log_density.shape
    shift = log_density.max(axis=2, keepdims=True)
    density = np.exp(log_density - shift)
    filtered, scale = np.empty((n_blocks, n_days, k)), np.empty((n_blocks, n_days))
    predicted = np.broadcast_to(start, (n_blocks, k))
    for day in range(n_days):
        joint = predicted * density[:, day]
        scale[:, day] = joint.sum(axis=1)
        filtered[:, day] = joint / scale[:, day, None]
        predicted = filtered[:, day] @ transition
    return filtered, density, scale, (np.log(scale) + shift[:, :, 0]).sum(axis=1)


def _fit_single_start(y, x, k, seed, max_iter, tolerance):
    """Run the EM algorithm once from a random start; blocks are independent sequences."""
    rng = np.random.default_rng(seed)
    persistence = rng.uniform(0.65, 0.90)
    transition = np.full((k, k), (1 - persistence) / (k - 1))
    np.fill_diagonal(transition, persistence)
    start = rng.dirichlet(np.ones(k))
    coefficients = np.zeros((k, x.shape[2]))
    coefficients[:, 0] = rng.choice(y.ravel(), size=k, replace=False)
    sd = np.full(k, y.std())

    previous, status, iteration = -np.inf, "Not converged", 0
    for iteration in range(1, max_iter + 1):
        # E-step: state probabilities given all days of the block.
        filtered, density, scale, block_likelihood = _forward(_log_density(y, x, coefficients, sd), start, transition)
        log_likelihood = block_likelihood.sum()
        if not np.isfinite(log_likelihood):
            status = "Failed (likelihood not finite)"
            break
        if log_likelihood - previous < tolerance:
            status = "Converged"
            break
        previous = log_likelihood
        backward, transitions = np.ones(filtered[:, 0].shape), np.zeros((k, k))
        smoothed = np.empty_like(filtered)
        smoothed[:, -1] = filtered[:, -1]
        for day in range(y.shape[1] - 2, -1, -1):
            weighted = density[:, day + 1] * backward / scale[:, day + 1, None]
            transitions += transition * (filtered[:, day].T @ weighted)
            backward = weighted @ transition.T
            smoothed[:, day] = filtered[:, day] * backward

        # M-step: update probabilities, regression coefficients and volatility of each state.
        start = smoothed[:, 0].mean(axis=0)
        transition = transitions / transitions.sum(axis=1, keepdims=True)
        for state in range(k):
            weights = smoothed[:, :, state]
            weighted_x = x * weights[:, :, None]
            coefficients[state] = np.linalg.lstsq(
                np.einsum("bti,btj->ij", weighted_x, x), np.einsum("bti,bt->i", weighted_x, y), rcond=None)[0]
            sd[state] = np.sqrt((weights * (y - x @ coefficients[state]) ** 2).sum() / weights.sum())
        if not (np.isfinite(sd).all() and (sd > 1e-6).all()):
            status = "Failed (a state collapsed to a single value)"
            break

    fit = None
    if status == "Converged":
        order = np.argsort(sd)
        fit = {"log_likelihood": float(log_likelihood), "start": start[order], "transition": transition[np.ix_(order, order)],
               "mean": coefficients[order, 0], "ar": coefficients[order, 1] if x.shape[2] == 2 else np.zeros(k), "sd": sd[order]}
    return fit, {"Status": status, "Log-Likelihood": log_likelihood, "Iterations": iteration}


def _regressors(lag, model):
    """Constant for the GWN-HMM; constant and one-day lag for the AR(1)-HMM."""
    return np.stack([np.ones_like(lag), lag], axis=2) if model == AR1 else np.ones((*lag.shape, 1))


def fit_models(coin, model, y, lag, config):
    """Estimate one model type for every k; return the best fit per k and the log of all starts."""
    x = _regressors(lag, model)
    fits, attempts = {}, []
    for k in config["k_values"]:
        if k == 1:
            # Without regimes the maximum-likelihood estimate is ordinary least squares.
            coefficients = np.linalg.lstsq(x.reshape(-1, x.shape[2]), y.ravel(), rcond=None)[0][None, :]
            sd = np.array([(y - x @ coefficients[0]).std()])
            starts = [({"log_likelihood": float(_log_density(y, x, coefficients, sd).sum()), "start": np.ones(1),
                        "transition": np.ones((1, 1)), "mean": coefficients[:, 0],
                        "ar": coefficients[:, 1] if model == AR1 else np.zeros(1), "sd": sd},
                       {"Status": "Converged", "Log-Likelihood": float(_log_density(y, x, coefficients, sd).sum()), "Iterations": 1})]
        else:
            starts = [_fit_single_start(y, x, k, config["random_seed"] + 1009 * k + i, config["max_iter"], config["tolerance"])
                      for i in range(1, config["n_initializations"] + 1)]
        converged = [fit for fit, _ in starts if fit is not None]
        best = max(converged, key=lambda fit: fit["log_likelihood"]) if converged else None
        fits[k] = {"model": model, "k": k, "nobs": y.size, **best} if best else None
        attempts.extend({"Coin": coin, "Number of States": k, "Start": i, **attempt} for i, (_, attempt) in enumerate(starts, 1))
    return fits, attempts


def convergence_table(attempts):
    """Number of converged starts and spread of their log-likelihoods per coin and k."""
    converged = attempts[attempts["Status"] == "Converged"]
    keys = ["Coin", "Number of States"]
    table = attempts.groupby(keys, sort=False).size().to_frame("Starts")
    table["Converged"] = converged.groupby(keys).size()
    table["Best Log-Likelihood"] = converged.groupby(keys)["Log-Likelihood"].max()
    table["Lowest Log-Likelihood"] = converged.groupby(keys)["Log-Likelihood"].min()
    return table.fillna({"Converged": 0}).astype({"Converged": int}).reset_index()


def parameter_table(models):
    """Parameters of every state; models = {(coin, k): fit}."""
    rows = []
    for (coin, k), fit in models.items():
        for s in range(k if fit else 0):
            stay = fit["transition"][s, s]
            row = {"Coin": coin, "Number of States": k, "State": f"State {s + 1}", "Mean (%)": 100 * fit["mean"][s]}
            if fit["model"] == AR1:
                row["AR(1) Coefficient"] = fit["ar"][s]
            rows.append({**row, "SD (%)": 100 * fit["sd"][s], "Probability of Staying": stay,
                         "Average Duration (Days)": 1 / (1 - stay) if stay < 1 else np.nan})
    return pd.DataFrame(rows)


def information_criteria(models):
    """AIC and BIC on the training set for every coin and k."""
    rows = []
    for (coin, k), fit in models.items():
        if fit is None:
            continue
        # Means and SDs, AR(1) coefficients, transition and initial probabilities.
        parameters = 2 * k + (k if fit["model"] == AR1 else 0) + k * (k - 1) + (k - 1)
        rows.append({"Coin": coin, "Number of States": k, "Parameters": parameters,
                     "AIC": 2 * parameters - 2 * fit["log_likelihood"],
                     "BIC": parameters * np.log(fit["nobs"]) - 2 * fit["log_likelihood"]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 3. State probabilities and evaluation
# ---------------------------------------------------------------------------

def score_models(models, returns, lags, split, set_name):
    """Log-likelihood per day of every block; one column per (coin, k), one row per block."""
    scores = {}
    for (coin, k), fit in models.items():
        y, lag = set_blocks(returns[coin], split, set_name), set_blocks(lags[coin], split, set_name)
        if fit is None:
            scores[(coin, k)] = np.full(len(y), np.nan)
            continue
        x = np.stack([np.ones_like(lag), lag], axis=2)
        log_density = _log_density(y, x, np.column_stack([fit["mean"], fit["ar"]]), fit["sd"])
        scores[(coin, k)] = _forward(log_density, fit["start"], fit["transition"])[3] / y.shape[1]
    return pd.DataFrame(scores)


def average_scores(scores):
    """Average the block scores over the coins; one column per k."""
    return scores.T.groupby(level=1).mean().T.where(scores.notna().all(axis=1), np.nan)


def select_states(average):
    """Smallest k >= 2 whose loss against the best k is within one standard error."""
    candidates = [k for k in average.columns if k >= 2 and average[k].notna().all()]
    best = average[candidates].mean().idxmax()
    for k in sorted(candidates):
        loss = average[best] - average[k]
        if loss.mean() <= loss.std(ddof=1) / np.sqrt(len(loss)):
            return int(k), int(best)


def score_table(scores):
    """Validation score per coin and k, with the loss to the best k and its standard error."""
    average = average_scores(scores)
    _, best = select_states(average)
    loss = average.rsub(average[best], axis=0)
    table = scores.mean().unstack(level=0)[list(dict.fromkeys(scores.columns.get_level_values(0)))]
    table["average"] = average.mean()
    table["loss to best k"] = loss.mean()
    table["standard error of loss"] = loss.std(ddof=1) / np.sqrt(len(loss))
    return table.rename_axis("Number of States")


def daily_probabilities(fit, returns, lags, split, set_name):
    """Filtered state probabilities per day, using only earlier days of the same block.

    returns and lags are the series of one coin. A day is assigned to a state when its
    probability is above 0.5; otherwise it is Uncertain.
    """
    rows = split[split["set"] == set_name]
    y, lag = set_blocks(returns, split, set_name), set_blocks(lags, split, set_name)
    x = np.stack([np.ones_like(lag), lag], axis=2)
    log_density = _log_density(y, x, np.column_stack([fit["mean"], fit["ar"]]), fit["sd"])
    filtered = _forward(log_density, fit["start"], fit["transition"])[0].reshape(-1, fit["k"])
    daily = pd.DataFrame(filtered, columns=[f"p_state_{s}" for s in range(1, fit["k"] + 1)])
    daily.insert(0, "date", rows["date"].to_numpy())
    daily.insert(1, "block", rows["block"].to_numpy())
    daily["log_return"], daily["lag"] = y.ravel(), lag.ravel()
    daily["label"] = hf.classify_state_probabilities(filtered)
    return daily


def forecast_rmse(fit, daily):
    """RMSE of the one-day-ahead return forecast inside the blocks, in percent."""
    filtered = daily[[f"p_state_{s}" for s in range(1, fit["k"] + 1)]]
    # The forecast of a day uses the probabilities of the day before in the same block.
    predicted = pd.DataFrame(filtered.to_numpy() @ fit["transition"], index=daily.index).groupby(daily["block"]).shift(1)
    state_forecast = fit["mean"] + np.outer(daily["lag"], fit["ar"])
    errors = daily["log_return"] - (predicted * state_forecast).sum(axis=1, skipna=False)
    return 100 * float(np.sqrt((errors.dropna() ** 2).mean()))


def regime_summary(coin, fit, daily):
    """Clarity and stability of the regimes; runs are counted inside the blocks."""
    runs = [run for _, group in daily.groupby("block") for run in hf._run_lengths(group["label"].to_numpy())]
    identified = [length for label, length in runs if label != "Uncertain"]
    shares = [daily["label"].eq(f"State {s}").mean() for s in range(1, fit["k"] + 1)]
    return {
        "Coin": coin, "Number of States": fit["k"], "Days": len(daily),
        "Uncertain Days (%)": 100 * daily["label"].eq("Uncertain").mean(),
        "Switches per 30 Days": 30 * (len(runs) - daily["block"].nunique()) / len(daily),
        "Mean Run Length (Days)": np.mean(identified) if identified else np.nan,
        "Smallest State Share (%)": 100 * min(shares),
    }


def state_summary(coin, fit, daily):
    """Realized mean and SD of the days in each state compared with the trained SD."""
    rows = []
    for s in range(fit["k"]):
        values = daily.loc[daily["label"] == f"State {s + 1}", "log_return"]
        realized = values.std() if len(values) > 1 else np.nan
        rows.append({
            "Coin": coin, "Number of States": fit["k"], "State": f"State {s + 1}", "Share of Days (%)": 100 * len(values) / len(daily),
            "Realized Mean (%)": 100 * values.mean(), "Realized SD (%)": 100 * realized,
            "Model SD (%)": 100 * fit["sd"][s], "Realized / Model SD": realized / fit["sd"][s],
        })
    return rows


def state_correlation(daily_by_model, coins, k, state):
    """Correlation of one state's probability between the coins."""
    return pd.DataFrame({
        coin: daily_by_model[(coin, k)].set_index("date")[f"p_state_{state}"] for coin in coins if (coin, k) in daily_by_model
    }).corr()


def correlation_table(daily_by_model, coins, k_values):
    """Average correlation over all pairs of coins for every state and k."""
    rows = []
    for k in [k for k in k_values if k >= 2]:
        row = {"Number of States": k}
        for state in range(1, k + 1):
            matrix = state_correlation(daily_by_model, coins, k, state).to_numpy()
            pairs = matrix[np.triu_indices_from(matrix, k=1)]
            row[f"State {state}"] = np.nanmean(pairs) if np.isfinite(pairs).any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows).set_index("Number of States")


def plot_states(daily_by_coin, close, k):
    """Close price of each coin with the evaluated days colored by state."""
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(len(daily_by_coin), 1, figsize=(14, 2.6 * len(daily_by_coin)), sharex=True, squeeze=False)
    for axis, (coin, daily) in zip(axes[:, 0], daily_by_coin.items()):
        axis.plot(close.index, close[coin], color="#C8CDD3", linewidth=0.9)
        for s in range(k):
            dates = daily.loc[daily["label"] == f"State {s + 1}", "date"]
            axis.scatter(dates, close.loc[dates, coin], s=7, color=STATE_COLORS[s], label=f"State {s + 1}")
        axis.set_yscale("log")
        axis.set_ylabel("Close (USD, log)")
        axis.set_title(coin.title(), loc="left", fontsize=11)
        axis.grid(alpha=0.25)
    axes[0, 0].legend(ncol=k, frameon=False, loc="lower right", bbox_to_anchor=(1, 1))
    figure.tight_layout()
    return figure


# ---------------------------------------------------------------------------
# 4. Saving and loading runs
# ---------------------------------------------------------------------------

def save_run(output_root, folder, config, split, models, tables, figures=None):
    """Save settings, split, fitted models, tables and charts in a new run_XXX folder."""
    run_id, run_dir = hf._create_numbered_run_dir(Path(output_root) / folder)
    hf._write_json(run_dir / "config.json", {"run_id": run_id, **config, "environment": hf.environment_info()})
    hf._write_json(run_dir / "models.json", [{"coin": coin, **fit} for (coin, _), fit in models.items() if fit is not None])
    split.to_csv(run_dir / "block_split.csv", index=False)
    for name, table in tables.items():
        table.to_csv(run_dir / f"{name}.csv", index=False)
    for name, figure in (figures or {}).items():
        figure.savefig(run_dir / f"{name}.png", dpi=150)
    return run_id, run_dir


def load_run(output_root, model, run_id="latest"):
    """Load the settings, split and fitted models of a saved full experiment."""
    folder = Path(output_root) / RUN_FOLDERS[model]
    if run_id == "latest":
        candidates = [path.parent for path in sorted(folder.glob("run_*/models.json"))
                      if json.loads((path.parent / "config.json").read_text())["experiment_mode"] == "baseline"]
        if not candidates:
            raise FileNotFoundError(f"No saved baseline run in {folder}; run the {model} notebook first.")
        run_dir = candidates[-1]
    else:
        run_dir = folder / run_id
    config = json.loads((run_dir / "config.json").read_text())
    models = {}
    for fit in json.loads((run_dir / "models.json").read_text()):
        coin = fit.pop("coin")
        models[(coin, fit["k"])] = {key: np.array(value) if isinstance(value, list) else value for key, value in fit.items()}
    split = pd.read_csv(run_dir / "block_split.csv", parse_dates=["date"])
    return {"run_id": run_dir.name, "config": config, "models": models, "split": split}


# ---------------------------------------------------------------------------
# 5. Standard output
# ---------------------------------------------------------------------------

def standard_output(fit, daily, overall_sd):
    """Daily probabilities in the format date, p_bull, p_bear, p_low_vol, p_high_vol.

    p_high_vol is the total probability of the states whose SD is above overall_sd (the SD of
    the whole training set). p_bull is the probability of a positive return given the states.
    """
    probabilities = daily[[f"p_state_{s}" for s in range(1, fit["k"] + 1)]].to_numpy()
    z = (fit["mean"] + np.outer(daily["lag"], fit["ar"])) / fit["sd"]
    p_up = 0.5 * (1 + np.vectorize(math.erf)(z / math.sqrt(2)))
    output = pd.DataFrame({"date": daily["date"], "p_bull": (probabilities * p_up).sum(axis=1).clip(0, 1)})
    output["p_bear"] = 1 - output["p_bull"]
    output["p_high_vol"] = probabilities[:, fit["sd"] > overall_sd].sum(axis=1).clip(0, 1)
    output["p_low_vol"] = 1 - output["p_high_vol"]
    output = output[hf.STANDARD_OUTPUT_COLUMNS].sort_values("date").reset_index(drop=True)
    if output["date"].duplicated().any() or not output.iloc[:, 1:].stack().between(0, 1).all():
        raise ValueError("The standard output contains duplicate dates or invalid probabilities.")
    return output
