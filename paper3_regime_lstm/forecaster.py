"""Known-information forecaster: tomorrow's regime from the regime rules and today's data.

Tomorrow's regime is a fixed function (Table 2, label_regimes.py) of tomorrow's 30-day
volatility and tomorrow's log return. 29 of the 30 returns in tomorrow's volatility
window are known today; only tomorrow's return r is not. So for each day t:

    for every candidate r:  vol(t+1) = std(returns t-28..t, r) * sqrt(365)
                            p_sigma, p_r, p_d with the run's training cutoffs
                            zone -> regime (a buffer zone keeps today's regime)
    P(regime g at t+1) = share of candidates that give g

Candidates use training returns only (training days of the run), so no future
information enters. Two variants, chosen on validation with the selection rule of
evaluate_test.py (switch F1 among macro-F1 >= persistence - 0.02, else macro-F1):
    unconditional  the training returns as they are
    scaled         training returns divided by the previous day's daily volatility,
                   times today's daily volatility (returns are larger in turbulent times)

Usage (from the repo root, after label_regimes.py and build_dataset.py for the run):
    python paper3_regime_lstm/forecaster.py --coin eth
Runs with the Rally regime ("rally": true) also give P_Rally (zone p_u = (p_sigma + p_r) / 2 > 0.85).
Writes, in the run's folder:
    mechanical_<prefix>.csv    per forecast day t: P_Low, P_High, P_Distress (, P_Rally), P_switch of
                               the chosen variant (the forecast for t+1), and both variants
    mechanical_test.json       variant table on validation, choice, test metrics
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np
import pandas as pd

import config
from label_regimes import BUFFER_1, BUFFER_2, DISTRESS, HIGH, LOW, RALLY, classify_zone
from train_lstm import metrics, prob_metrics

MACRO_F1_MARGIN = 0.02
VARIANTS = ["unconditional", "scaled"]


def zones(ps: np.ndarray, pd_: np.ndarray, pu: np.ndarray | None = None) -> np.ndarray:
    """Vectorised classify_zone (same order of checks): 0 Low, 1 High, 2 Distress, 3 Rally
    (only when pu is given), -1 buffer."""
    z = np.full(ps.shape, -1)
    z[ps < 0.3] = 0
    z[(ps > 0.4) & (ps <= 0.6)] = 1
    if pu is not None:
        z[pu > 0.85] = 3           # needs p_sigma > 0.7, so it never meets Low or High
    z[pd_ > 0.85] = 2              # checked first in classify_zone, so it overrides
    return z


def forecast(returns: pd.Series, vol: pd.Series, today: np.ndarray, train: np.ndarray,
             variant: str, rally: bool = False) -> np.ndarray:
    """P(Low, High, Distress (, Rally)) for t+1 at every row t (returns/vol on the run's rows,
    with 28 earlier returns available in `returns` before the first row)."""
    n_classes = 4 if rally else 3
    r_all = returns.to_numpy()
    first = len(returns) - len(today)
    vol_ref = np.sort(vol.to_numpy()[first:][train])
    ret_ref = np.sort(r_all[first:][train])
    cand = r_all[first:][train]
    if variant == "scaled":
        prev_vol = vol.shift(1).to_numpy()[first:][train] / math.sqrt(365)
        z = cand / prev_vol
        z = z[np.isfinite(z)]
    p = np.zeros((len(today), n_classes))
    p_r = np.searchsorted(ret_ref, cand, side="right") / len(ret_ref)     # unconditional: fixed
    for i in range(len(today)):
        t = first + i
        window = r_all[t - 28:t + 1]                       # the 29 returns that stay
        if variant == "scaled":
            x = z * vol.iloc[t] / math.sqrt(365)
            p_r = np.searchsorted(ret_ref, x, side="right") / len(ret_ref)
        else:
            x = cand
        s, q = window.sum(), (window ** 2).sum()
        var = (q + x ** 2 - (s + x) ** 2 / 30) / 29        # sample variance of the 30 returns
        v = np.sqrt(np.maximum(var, 0)) * math.sqrt(365)
        ps = np.searchsorted(vol_ref, v, side="right") / len(vol_ref)
        reg = zones(ps, (ps + 1 - p_r) / 2, (ps + p_r) / 2 if rally else None)
        reg = np.where(reg < 0, today[i], reg)
        p[i] = np.bincount(reg, minlength=n_classes) / len(reg)
    return p


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--coin", choices=config.SINGLE, default="btc")
    args = parser.parse_args()
    folder = config.outputs(args.coin)
    lab = pd.read_csv(folder / f"{config.regimes_name(args.coin)}.csv", parse_dates=["date"])
    data = pd.read_csv(config.data_path(args.coin), parse_dates=["date"]).set_index("date")
    span = data.loc[lab["date"].iloc[0] - pd.Timedelta(days=28):lab["date"].iloc[-1]]
    if len(span) != len(lab) + 28 or span["log_return"].isna().any():
        raise ValueError("The 28 days before the first labelled day, or a labelled day, has no return")
    classes = config.classes(args.coin)
    rally = config.rally(args.coin)
    today = lab["regime"].map({c: i for i, c in enumerate(classes)}).to_numpy()
    train = (lab["split"] == "train").to_numpy()
    # sanity check: the vectorised zones equal label_regimes.classify_zone
    pu = lab["p_u"].to_numpy() if rally else None
    z = zones(lab["p_sigma"].to_numpy(), lab["p_d"].to_numpy(), pu)
    names = {0: LOW, 1: HIGH, 2: DISTRESS, 3: RALLY, -1: None}
    ref = [classify_zone(a, b, c) for a, b, c in
           zip(lab["p_sigma"], lab["p_d"], pu if rally else [None] * len(lab))]
    if any((names[k] or "buffer") != (r if r not in (BUFFER_1, BUFFER_2) else "buffer") for k, r in zip(z, ref)):
        raise AssertionError("zones() differs from classify_zone")

    probs = {v: forecast(span["log_return"], span["volatility_30d_annualized"], today, train, v, rally)
             for v in VARIANTS}
    # Score on the LSTM's own samples: target day t+1 uses the forecast made on day t
    npz = np.load(folder / "lstm_dataset_base.npz")
    row_of = pd.Series(np.arange(len(lab)), index=lab["date"])

    def scores(variant: str, split: str) -> dict:
        targets = pd.to_datetime(npz[f"date_{split}"])
        rows = row_of[targets - pd.Timedelta(days=1)].to_numpy()
        p = probs[variant][rows]
        y, prev = npz[f"y_{split}"], npz[f"prev_{split}"]
        p_switch = 1 - p[np.arange(len(p)), prev]
        return {**metrics(y, p.argmax(1), prev, classes), **prob_metrics(y, prev, p_switch)}

    yva, pva = npz["y_validation"], npz["prev_validation"]
    floor = metrics(yva, pva, pva, classes)["macro_f1"] - MACRO_F1_MARGIN
    table = pd.DataFrame({v: scores(v, "validation") for v in VARIANTS}).T
    ok = table[table["macro_f1"] >= floor]
    # on a tie the first variant (unconditional, the simpler one) is kept
    chosen = (ok["switch_f1"].idxmax() if len(ok) else table["macro_f1"].idxmax())
    test = scores(chosen, "test")

    p = probs[chosen]
    out = pd.DataFrame({"date": lab["date"], **{f"P_{c}": p[:, g] for g, c in enumerate(classes)},
                        "P_switch": 1 - p[np.arange(len(p)), today]})
    for v in VARIANTS:
        out[f"P_switch_{v}"] = 1 - probs[v][np.arange(len(p)), today]
    out.to_csv(folder / f"mechanical_{config.prefix(args.coin)}.csv", index=False,
               date_format="%Y-%m-%d", float_format="%.5f")
    result = {"chosen": chosen, "validation_floor": floor,
              "validation": table.round(4).to_dict(orient="index"), "test": test}
    (folder / "mechanical_test.json").write_text(json.dumps(result, indent=2, default=float))
    print(f"{args.coin}: chosen {chosen}")
    print(table[["macro_f1", "switch_f1", "switch_recall", "false_switch", "top3n_switches"]].round(3).to_string())
    n_sw = int((npz["y_test"] != npz["prev_test"]).sum())
    print(f"test: macro-F1 {test['macro_f1']:.3f}, switches caught {round(test['switch_recall'] * n_sw)} of "
          f"{n_sw}, false-switch rate {test['false_switch']:.4f}, top-3n {test['top3n_switches']}, "
          f"Brier {test['brier_switch']:.4f}")


if __name__ == "__main__":
    main()
