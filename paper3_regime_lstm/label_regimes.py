"""Step 1: label one coin's daily regimes following Agakishiev et al. (2025), Table 2.

- Data and first date: per coin, from runs.json.
- p_sigma: percentile rank of volatility_30d_annualized.
- p_r:     percentile rank of the 1-day log_return.
- Percentile cutoffs come from the training days only (start to 2021-12-31, or the
  training blocks of a block run) of that coin and are applied unchanged to every day.
- Distress score p_d = (p_sigma + 1 - p_r) / 2.
- Rally score p_u = (p_sigma + p_r) / 2 (runs with "rally": true in runs.json only; not in the
  paper): its mirror, high volatility and a very large rise.

Each day is first placed in a Table 2 zone, checked in this order:
  1. p_d > 0.85                              -> Distress
     p_u > 0.85 (rally runs only)            -> Rally (never on a Distress day: both need p_sigma > 1.2)
  2. p_sigma < 0.3                           -> Low
  3. 0.3 <= p_sigma <= 0.4                   -> Buffer 1
  4. 0.4 < p_sigma <= 0.6                    -> High
  5. 0.6 < p_sigma <= 0.7, or p_d <= 0.85    -> Buffer 2
     (the "or" covers p_sigma > 0.7 without distress)
Low, High, Distress (and Rally) days take that regime; buffer days keep the previous
day's regime. The first day, if it falls in a buffer, gets Low when
p_sigma <= 0.5, else High. The zone is saved next to the regime in the CSV.

Usage (from the repo root):
    python paper3_regime_lstm/label_regimes.py --coin eth
--data and --out override the coin's paths in runs.json. For a run with a split_file
in runs.json (the random-block runs, e.g. btc_blocks), each day's split comes from that
file instead of the dates below; "gap" days are labelled but used nowhere.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import config

TRAIN_END = "2021-12-31"
VAL_END = "2023-12-31"
LOW, HIGH, DISTRESS, RALLY = "Low", "High", "Distress", "Rally"
REGIMES = (LOW, HIGH, DISTRESS, RALLY)
BUFFER_1, BUFFER_2 = "Buffer 1", "Buffer 2"


def percentile_rank(values: pd.Series, reference: pd.Series) -> pd.Series:
    """Share of reference (training) values <= each value, in [0, 1]."""
    ref = np.sort(reference.dropna().to_numpy())
    return pd.Series(np.searchsorted(ref, values.to_numpy(), side="right") / len(ref),
                     index=values.index)


def classify_zone(ps: float, pd_: float, pu: float | None = None) -> str:
    """Table 2 zone for one day. Distress (and Rally, when pu is given) is checked first so it
    overrides Buffer 2."""
    if pd_ > 0.85:
        return DISTRESS
    if pu is not None and pu > 0.85:
        return RALLY
    if ps < 0.3:
        return LOW
    if 0.3 <= ps <= 0.4:  # Table 2 says 0.3 < p_sigma; p_sigma == 0.3 exactly also lands here
        return BUFFER_1
    if 0.4 < ps <= 0.6:
        return HIGH
    if 0.6 < ps <= 0.7 or pd_ <= 0.85:
        return BUFFER_2
    raise ValueError(f"p_sigma={ps}, p_d={pd_} matches no Table 2 zone")


def assign_regimes(zones: pd.Series, p_sigma: pd.Series) -> pd.Series:
    """Turn zones into regimes: a buffer day keeps the previous day's regime."""
    regimes = []
    previous = None
    for zone, ps in zip(zones, p_sigma):
        if zone in REGIMES:
            current = zone
        elif previous is None:  # first day falls in a buffer
            current = LOW if ps <= 0.5 else HIGH
        else:
            current = previous
        regimes.append(current)
        previous = current
    return pd.Series(regimes, index=zones.index)


def split_name(date: pd.Timestamp) -> str:
    if date <= pd.Timestamp(TRAIN_END):
        return "train"
    if date <= pd.Timestamp(VAL_END):
        return "validation"
    return "test"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--coin", choices=config.SINGLE, default="btc")
    parser.add_argument("--data", default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    start, name = config.start(args.coin), config.regimes_name(args.coin)
    out = Path(args.out or config.outputs(args.coin))
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.data or config.data_path(args.coin), parse_dates=["date"])
    df = df[df["date"] >= start].reset_index(drop=True)
    features = ["log_return", "volatility_30d_annualized", "drawdown_from_30d_peak"]
    missing = df[features].isna().sum()
    if missing.any():
        raise ValueError(f"Blank feature values after {start}:\n{missing[missing > 0]}")

    df["split"] = df["date"].map(split_name)                 # replaced below for block runs
    split_file = config.split_file(args.coin)
    if split_file is not None:
        blocks = pd.read_csv(split_file, parse_dates=["date"]).set_index("date")["split"]
        df["split"] = df["date"].map(blocks)
        if df["split"].isna().any():
            raise ValueError(f"{split_file} has no split for some dates")
    train = df["split"] == "train"
    df["p_sigma"] = percentile_rank(df["volatility_30d_annualized"],
                                    df.loc[train, "volatility_30d_annualized"])
    df["p_r"] = percentile_rank(df["log_return"], df.loc[train, "log_return"])
    df["p_d"] = (df["p_sigma"] + 1 - df["p_r"]) / 2
    rally = config.rally(args.coin)
    if rally:
        df["p_u"] = (df["p_sigma"] + df["p_r"]) / 2
        df["zone"] = [classify_zone(ps, pd_, pu) for ps, pd_, pu in zip(df["p_sigma"], df["p_d"], df["p_u"])]
    else:
        df["zone"] = [classify_zone(ps, pd_) for ps, pd_ in zip(df["p_sigma"], df["p_d"])]
    df["regime"] = assign_regimes(df["zone"], df["p_sigma"])
    df["switch"] = (df["regime"] != df["regime"].shift()).astype(int)
    df.loc[0, "switch"] = 0
    cols = ["date", "close", *features, "p_sigma", "p_r", "p_d", *(["p_u"] if rally else []),
            "zone", "regime", "switch", "split"]
    df[cols].to_csv(out / f"{name}.csv", index=False, date_format="%Y-%m-%d")

    # Summary: days per regime and switches per split
    counts = df.pivot_table(index="split", columns="regime", values="date",
                            aggfunc="count", fill_value=0)
    counts = counts.reindex(index=["train", "validation", "test", "gap"],
                            columns=config.classes(args.coin), fill_value=0)
    counts["switches"] = df.groupby("split")["switch"].sum()
    counts["days"] = df.groupby("split").size()
    runs = df.groupby((df["switch"] == 1).cumsum())
    run_table = pd.DataFrame({"regime": runs["regime"].first(), "length": runs.size()})
    durations = run_table.groupby("regime")["length"].agg(["count", "median", "mean", "max"])
    one_day = (run_table["length"] == 1).groupby(run_table["regime"]).sum()
    durations["one_day_runs"] = one_day

    lines = [
        f"Rows: {len(df)} days, {df['date'].min().date()} to {df['date'].max().date()}",
        "",
        "Days per regime and switches by split:",
        counts.to_string(),
        "",
        "Regime run lengths (days):",
        durations.round(1).to_string(),
    ]
    summary = "\n".join(lines)
    (out / "regime_summary.txt").write_text(summary + "\n", encoding="utf-8")
    print(summary)

    plot(df, out / f"{name}.png", config.label(args.coin), split_file is None)


def plot(df: pd.DataFrame, path: Path, label: str, chronological: bool = True) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {LOW: "#2e7d32", HIGH: "#f9a825", DISTRESS: "#c62828", RALLY: "#1565c0"}
    fig, ax = plt.subplots(figsize=(14, 6), dpi=150)
    for regime, color in colors.items():
        if not (df["regime"] == regime).any() and regime == RALLY:
            continue
        y = df["close"].where(df["regime"] == regime)
        ax.scatter(df["date"], y, s=2, color=color, label=regime)
    ax.plot(df["date"], df["close"], color="#9e9e9e", lw=0.4, zorder=0)
    if not chronological:      # shade the held-out blocks instead of split lines
        for s, shade in (("validation", "#bbdefb"), ("test", "#e1bee7")):
            for _, g in df[df["split"] == s].groupby((df["split"] != s).cumsum()):
                ax.axvspan(g["date"].iloc[0], g["date"].iloc[-1], color=shade, alpha=0.5, lw=0)
    for boundary in ((TRAIN_END, VAL_END) if chronological else ()):
        ax.axvline(pd.Timestamp(boundary), color="black", ls="--", lw=0.8)
    ax.set_yscale("log")
    ax.set_ylabel(f"{label} close (log scale)")
    ax.set_title(f"{label} regimes " + ("(dashed lines: train | validation | test)" if chronological
                 else "(shaded: validation blue, test purple; random 90-day blocks)"))
    ax.legend(markerscale=6, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
