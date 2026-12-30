"""The team's random 90-day split (combiner step 1) as Paper 3 runs: one split file and one run per seed and coin.

Input: team_split/data_split_90_days.csv, a copy of data_split/data_split_90_days.csv on branch
paper4-yichi (the split all papers use: 36 blocks of 90 days, 2017-11-04 to 2026-09-17, 60/20/20,
seeds 42, 1, 2, 3, 4, 21, 78). It holds dates only.

For each seed, outputs/team90/split_seed_<seed>.csv (date, block, split) covers every day from the
earliest coin start (config.FIRST) to config.LAST, in the format of config.make_block_split:
- train / validation / test: the team's set of that day;
- gap: days outside the team table (BTC and LTC before 2017-11-04, every coin after 2026-09-17).
  They are only history: the 30-day features and the regime carry-over use them, but no cutoff,
  candidate return, scaler, model or score does;
- gap: training days within config.GAP_DAYS (33 = 30-day features + 3-day window) of a validation or
  test day, as in Paper 3's own block runs, so no training sample uses a held-out day as input.
  Validation and test days are all kept, so Paper 3 covers every day the team scores.

runs_team90.json gets one run per coin and seed, <coin>_team90_s<seed>: the regime LSTM and the
forecaster, with the Rally regime, no LIME. config.py adds these runs to runs.json.

Usage (from the repo root):
    python paper3_regime_lstm/team_split.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import config

TEAM_FILE = config.MODEL / "team_split" / "data_split_90_days.csv"
OUT = config.MODEL / "outputs" / "team90"
COINS = ["btc", "eth", "ltc", "xmr"]


def seeds() -> list[int]:
    team = pd.read_csv(TEAM_FILE, nrows=1)
    return [int(c.removeprefix("seed_")) for c in team.columns if c.startswith("seed_")]


def split_path(seed: int) -> str:
    """Path relative to the model folder, as runs.json uses."""
    return f"outputs/team90/split_seed_{seed}.csv"


def seed_split(team: pd.DataFrame, seed: int) -> pd.DataFrame:
    dates = pd.date_range(config.FIRST, config.LAST, name="date")
    t = team.set_index("date").reindex(dates)
    split = t[f"seed_{seed}"].fillna("gap").to_numpy(dtype=object)
    held_out = (split == "validation") | (split == "test")
    split[(split == "train") & config.within(held_out, config.GAP_DAYS)] = "gap"
    return pd.DataFrame({"date": dates, "block": t["block"].fillna(-1).astype(int).to_numpy(),
                         "split": split})


def main() -> None:
    team = pd.read_csv(TEAM_FILE, parse_dates=["date"])
    if (team["date"].diff().dropna() != pd.Timedelta(days=1)).any():
        raise ValueError(f"{TEAM_FILE} skips days")
    OUT.mkdir(parents=True, exist_ok=True)
    runs, rows = {}, []
    for seed in seeds():
        df = seed_split(team, seed)
        df.to_csv(config.MODEL / split_path(seed), index=False, date_format="%Y-%m-%d")
        rows.append({"seed": seed, **df["split"].value_counts().to_dict()})
        # the team's sets are unchanged on validation and test days
        merged = team[["date", f"seed_{seed}"]].merge(df, on="date")
        for s in ("validation", "test"):
            if not ((merged[f"seed_{seed}"] == s) == (merged["split"] == s)).all():
                raise AssertionError(f"seed {seed}: {s} days differ from the team table")
        for coin in COINS:
            runs[f"{coin}_team90_s{seed}"] = {
                "coin": coin, "label": f"{config.DATA[coin]['label']} (team split, seed {seed})",
                "prefix": coin, "outputs": f"outputs/team90/seed_{seed}/{coin}",
                "split_file": split_path(seed), "sets": ["regime"], "forecaster": True,
                "rally": True, "lime": False, "team_seed": seed}
    config.TEAM_RUNS_FILE.write_text(json.dumps(runs, indent=2) + "\n", encoding="utf-8")
    print(f"{len(runs)} runs written to {config.TEAM_RUNS_FILE.name}")
    print("Days per split and seed (calendar " f"{config.FIRST} to {config.LAST}):")
    print(pd.DataFrame(rows).fillna(0).set_index("seed").astype(int).to_string())


if __name__ == "__main__":
    main()
