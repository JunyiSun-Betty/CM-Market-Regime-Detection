"""Step 2: build LSTM inputs from the step-1 regime labels.

- Two input sets (--features):
    base    log_return, volatility_30d_annualized, drawdown_from_30d_peak (3 per day)
    regime  the same 3 + a one-hot of that day's regime (Low, High, Distress), as in
            the paper's Table 8 (6 per day). The regime on day t is known at the
            close of day t, so it uses no future information.
    mech    `regime` + per day the known-information forecast for the next day
            (P_Low, P_High, P_Distress from forecaster.py) and that day's
            p_sigma and p_d (11 per day). All are known at the close of the day: the
            forecast uses the 29 latest returns and training data only.
- Window: features on days t-2, t-1, t  ->  target = regime on day t+1.
- A sample belongs to the split of its TARGET day (train <= 2021-12-31,
  validation 2022-2023, test 2024+). Windows may use earlier days' features,
  which are already known at prediction time.
- Standardization: mean and std from training feature rows only.
- Loss weights (paper Eq. 2), computed on training targets only:
      w = (1 - lam) * T / n_class(g)
          + lam * S / n_switch_class(g) * I{target is a switch}
  T = training samples, n_class(g) = training samples whose target is g,
  S = training switch samples, n_switch_class(g) = switch samples whose target is g.
  A switch sample is one whose target regime differs from the regime on day t.
  Note: the printed Eq. 2 omits the indicator on t; without it every day of a
  class would get the same weight and switches would not be emphasised, which
  contradicts the paper's text, so the indicator is included here.
  The weights are saved as computed (not rescaled). Their mean falls from 3 at
  lambda 0 to about 0.08 at lambda 1; Adam's per-parameter step scaling makes
  training almost insensitive to that, but loss values are not comparable across lambda.

Pooled runs (runs with members in runs.json, e.g. pooled, pooled_blocks) stack the members'
datasets instead of building windows:
- Each coin's windows, labels and scaling come from its own run, so no window crosses
  from one coin to another and "High" means high for that coin.
- All coins use the same split dates, so no coin's validation or test period is in
  another coin's training data.
- The Eq. 2 weights are recomputed on the pooled training targets.
- coin_<split> records which coin each sample belongs to.

Usage (from the repo root, after label_regimes.py; --features mech also after forecaster.py):
    python paper3_regime_lstm/build_dataset.py --coin eth --features base
    python paper3_regime_lstm/build_dataset.py --coin pooled --features base   (after every member)
Writes outputs/lstm_dataset_<features>.npz, dataset_summary_<features>.txt, scaler.json
(pooled: lstm_dataset_<features>.npz and dataset_summary.txt).
--labels and --out override the coin's paths in runs.json (single-coin runs only).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import config

FEATURES = ["log_return", "volatility_30d_annualized", "drawdown_from_30d_peak"]
CLASSES = ["Low", "High", "Distress"]          # class index 0, 1, 2
WINDOW = 3
LAMBDAS = [0.0, 0.25, 0.5, 0.75, 1.0]
SPLITS = ["train", "validation", "test"]


def eq2_weights(y: np.ndarray, is_switch: np.ndarray, lam: float, n_classes: int = len(CLASSES)) -> np.ndarray:
    T = len(y)
    S = is_switch.sum()
    w = np.zeros(T)
    for g in range(n_classes):
        in_g = y == g
        n_g = in_g.sum()
        if n_g == 0:
            continue
        w[in_g] += (1 - lam) * T / n_g
        n_sw_g = (in_g & is_switch).sum()
        if n_sw_g > 0:
            w[in_g & is_switch] += lam * S / n_sw_g
    return w


def build_pooled(run: str, features: str) -> None:
    """Stack the members' datasets of one feature set (see the module docstring)."""
    out = config.outputs(run)
    out.mkdir(parents=True, exist_ok=True)
    coins = config.members(run)
    missing = [c for c in coins if not (config.outputs(c) / f"lstm_dataset_{features}.npz").exists()]
    if missing:
        raise SystemExit(f"Build the '{features}' dataset of {', '.join(missing)} first")
    parts = {c: dict(np.load(config.outputs(c) / f"lstm_dataset_{features}.npz")) for c in coins}
    names = parts[coins[0]]["input_names"]
    if any(list(p["input_names"]) != list(names) for p in parts.values()):
        raise ValueError("The coins' datasets have different inputs")
    arrays = {"input_names": names}
    if "classes" in parts[coins[0]]:
        arrays["classes"] = parts[coins[0]]["classes"]
    for s in SPLITS:
        for k in ["X", "y", "prev", "date"]:
            arrays[f"{k}_{s}"] = np.concatenate([parts[c][f"{k}_{s}"] for c in coins])
        arrays[f"coin_{s}"] = np.concatenate([np.full(len(parts[c][f"y_{s}"]), c) for c in coins])
    y, prev = arrays["y_train"], arrays["prev_train"]
    for lam in LAMBDAS:
        arrays[f"w_train_lambda_{lam}"] = eq2_weights(y, y != prev, lam).astype(np.float32)
    np.savez(out / f"lstm_dataset_{features}.npz", **arrays)

    # Targets are the same in every feature set, so one summary covers all
    rows = []
    for s in SPLITS:
        for c in coins + ["all"]:
            m = np.ones(len(arrays[f"y_{s}"]), bool) if c == "all" else arrays[f"coin_{s}"] == c
            y, prev = arrays[f"y_{s}"][m], arrays[f"prev_{s}"][m]
            rows.append([s, c, len(y), *[(y == g).sum() for g in range(3)], (y != prev).sum()])
    text = pd.DataFrame(rows, columns=["split", "coin", "samples", *CLASSES, "switches"]).to_string(index=False)
    (out / "dataset_summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--coin", choices=list(config.COINS), default="btc")
    parser.add_argument("--labels", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--features", choices=["base", "regime", "mech"], default="base")
    args = parser.parse_args()
    if args.coin not in config.SINGLE:
        build_pooled(args.coin, args.features)
        return
    out = Path(args.out or config.outputs(args.coin))
    labels = args.labels or out / f"{config.regimes_name(args.coin)}.csv"
    out.mkdir(parents=True, exist_ok=True)
    classes = config.classes(args.coin)          # Low, High, Distress (+ Rally in rally runs)
    if args.features == "mech" and config.rally(args.coin):
        raise SystemExit("The mech set has no Rally forecast inputs; not supported for rally runs")

    df = pd.read_csv(labels, parse_dates=["date"])
    if (df["date"].diff().dropna() != pd.Timedelta(days=1)).any():
        raise ValueError("Dates are not consecutive: a 3-day window or its target would skip days")
    label = df["regime"].map({c: i for i, c in enumerate(classes)})
    if label.isna().any():
        raise ValueError(f"Regimes outside {classes}: {sorted(set(df.loc[label.isna(), 'regime']))}")
    label = label.to_numpy().astype(int)

    train_rows = df["split"] == "train"
    mean = df.loc[train_rows, FEATURES].mean()
    std = df.loc[train_rows, FEATURES].std(ddof=0)
    X_all = ((df[FEATURES] - mean) / std).to_numpy(dtype=np.float32)
    # Names of the per-day inputs, in column order (saved in the npz for LIME labels later)
    input_names = list(FEATURES)
    if args.features in ("regime", "mech"):
        # Add each day's own regime as 3 columns: Low -> [1,0,0], High -> [0,1,0],
        # Distress -> [0,0,1]. 0/1 columns are left unstandardised.
        # In a window t-2..t the last step holds the regime on day t (= prev_*),
        # which is known at the close of day t, so nothing from day t+1 leaks in.
        # (Rally runs: a fourth column for Rally.)
        one_hot = np.eye(len(classes), dtype=np.float32)[label]
        X_all = np.concatenate([X_all, one_hot], axis=1)
        input_names += [f"regime_{c}" for c in classes]
    if args.features == "mech":
        mech_path = out / f"mechanical_{Path(labels).name.removesuffix('_regimes.csv')}.csv"
        mech = pd.read_csv(mech_path, parse_dates=["date"])
        cols = ["P_Low", "P_High", "P_Distress"]
        extra = df[["date", "p_sigma", "p_d"]].merge(mech[["date", *cols]], on="date", how="left")
        if extra.isna().any().any() or len(extra) != len(df):
            raise ValueError(f"{mech_path} does not cover every labelled day")
        # probabilities and percentiles lie in [0, 1]: left unstandardised, like the one-hot
        X_all = np.concatenate([X_all, extra[cols + ["p_sigma", "p_d"]].to_numpy(np.float32)], axis=1)
        input_names += ["next_P_Low", "next_P_High", "next_P_Distress", "p_sigma", "p_d"]

    # sample i: window ends at day t = i + WINDOW - 1, target day t + 1
    X, y, prev, tdate, split = [], [], [], [], []
    for t in range(WINDOW - 1, len(df) - 1):
        X.append(X_all[t - WINDOW + 1: t + 1])
        y.append(label[t + 1])
        prev.append(label[t])
        tdate.append(df["date"].iloc[t + 1])
        split.append(df["split"].iloc[t + 1])
    X = np.stack(X)
    y = np.array(y)
    prev = np.array(prev)
    tdate = np.array(tdate, dtype="datetime64[D]")
    split = np.array(split)
    is_switch = y != prev

    tr = split == "train"
    weights = {lam: eq2_weights(y[tr], is_switch[tr], lam, len(classes)) for lam in LAMBDAS}

    arrays = {}
    for name in ["train", "validation", "test"]:
        m = split == name
        arrays[f"X_{name}"] = X[m]
        arrays[f"y_{name}"] = y[m]
        arrays[f"prev_{name}"] = prev[m]          # regime on day t, for baselines
        arrays[f"date_{name}"] = tdate[m].astype(str)
    for lam, w in weights.items():
        arrays[f"w_train_lambda_{lam}"] = w.astype(np.float32)
    arrays["input_names"] = np.array(input_names)
    arrays["classes"] = np.array(classes)
    # One file per feature set, so both can be trained and compared side by side
    np.savez(out / f"lstm_dataset_{args.features}.npz", **arrays)
    # The scaler covers the 3 numeric features only, so it is the same for both sets
    (out / "scaler.json").write_text(json.dumps(
        {"features": FEATURES, "mean": mean.tolist(), "std": std.tolist()}, indent=2))

    # Summary
    header = (f"Feature set '{args.features}': window {WINDOW} days x {len(input_names)} inputs "
              f"({', '.join(input_names)}); target = next-day regime")
    lines = [header, ""]
    rows = []
    for name in ["train", "validation", "test"]:
        m = split == name
        counts = [(y[m] == g).sum() for g in range(len(classes))]
        rows.append([name, m.sum(), *counts, is_switch[m].sum(),
                     str(tdate[m][0]), str(tdate[m][-1])])
    lines.append(pd.DataFrame(rows, columns=["split", "samples", *classes, "switches",
                                              "first target", "last target"]).to_string(index=False))
    lines += ["", "Scaler (training rows):",
              pd.DataFrame({"mean": mean, "std": std}).to_string(), ""]

    ytr, swtr = y[tr], is_switch[tr]
    wrows = []
    for lam, w in weights.items():
        r = {"lambda": lam}
        for g, c in enumerate(classes):
            r[f"{c} no-switch"] = w[(ytr == g) & ~swtr].mean() if ((ytr == g) & ~swtr).any() else np.nan
            r[f"{c} switch"] = w[(ytr == g) & swtr].mean() if ((ytr == g) & swtr).any() else np.nan
        # Overall scale of this lambda's weights (3 at lambda 0, ~0.08 at lambda 1),
        # shown so the training-loss scale can be read correctly across lambdas
        r["mean weight"] = w.mean()
        r["share of total weight on switch days"] = w[swtr].sum() / w.sum()
        wrows.append(r)
    lines += ["Eq. 2 weights per training sample (mean by target class and switch status):",
              pd.DataFrame(wrows).round(3).to_string(index=False)]
    summary = "\n".join(lines)
    # One summary per feature set, next to its npz
    (out / f"dataset_summary_{args.features}.txt").write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
