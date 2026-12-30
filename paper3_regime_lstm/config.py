"""Which runs exist, where their data and outputs are, and which day belongs to which split.

Settings come from two files:
    runs.json                          (this folder) one entry per run, paths relative to this folder
    ../data_preprocessing/coins.json   per-coin data settings, paths relative to data_preprocessing/

Runs: btc, eth, ltc, xmr   one coin each (chronological split)
      pooled               one model on btc + eth + ltc + xmr
      btc_common           BTC from the ETH/XMR start date, for a like-for-like comparison
      btc_before           the first BTC analysis, on the team file before the snapshot-day fix
      <coin>_blocks, pooled_blocks   the same with random 90-day blocks (below)
      <coin>_team90_s<seed>          the team's 90-day split, 7 seeds, with the Rally regime
                                     (runs_team90.json, written by team_split.py)

A run entry has: coin (its data), outputs, sets (feature sets trained), and optionally label,
start, prefix (file names, default: coin), data_file (instead of the coin's file),
split_file (random blocks), members (pooled runs), forecaster (run forecaster.py),
lime (default true), rally (fourth regime, default false), team_seed (team runs).

Chronological split (label_regimes.split_name): train to 2021-12-31, validation 2022-2023,
test from 2024-01-01.

Random-block split (python paper3_regime_lstm/config.py --make-block-split), an alternative:
- The calendar from FIRST to LAST is cut into blocks of BLOCK_DAYS days. Each block is
  assigned to train, validation or test at random, with a fixed seed. The number of blocks
  per split is fixed (SHARES of the total, rounded; train gets the rest) and only which
  blocks go where is random. (A first version drew each block independently; that draw
  gave 7 validation blocks and ETH only 2 validation switches, so the counts were fixed.)
- The same calendar is used for every coin, so a date is in the same split for all of
  them (the coins move together; the pooled model must not train on one coin's test days).
- Gap: a training day within GAP_DAYS of any validation or test day, before or after it,
  becomes "gap", and so does a validation day within GAP_DAYS of a test day. GAP_DAYS =
  30 days of feature history + the 3-day input window, so no kept training sample uses a
  held-out day as input, and regime runs that reach into a held-out block are cut off.
  Samples whose target day is "gap" are not used anywhere.
Writes outputs/blocks90/split.csv (date, block, split) and split_settings.json, and prints days
and switches per split for every coin's chronological labels (switches are counted on those
labels; the block runs relabel with their own cutoffs).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

MODEL = Path(__file__).resolve().parent
ROOT = MODEL.parent
DATA_LAYER = ROOT / "data_preprocessing"
COINS = json.loads((MODEL / "runs.json").read_text(encoding="utf-8"))
# The 28 team-split runs (team_split.py writes this file); they are added to the runs above.
TEAM_RUNS_FILE = MODEL / "runs_team90.json"
if TEAM_RUNS_FILE.exists():
    COINS.update(json.loads(TEAM_RUNS_FILE.read_text(encoding="utf-8")))
DATA = json.loads((DATA_LAYER / "coins.json").read_text(encoding="utf-8"))
SINGLE = [c for c in COINS if "members" not in COINS[c]]

# Regime classes in index order. Rally (index 3) exists only in runs with "rally": true,
# so the indices of Low, High and Distress never change.
CLASSES = ["Low", "High", "Distress"]
RALLY_CLASSES = CLASSES + ["Rally"]

FIRST, LAST = "2014-04-28", "2026-10-31"
BLOCK_DAYS = 90
GAP_DAYS = 33
SHARES = {"train": 0.70, "validation": 0.15, "test": 0.15}
SEED = 0


def label(run: str) -> str:
    r = COINS[run]
    return r.get("label") or DATA[r["coin"]]["label"]


def start(run: str) -> str:
    r = COINS[run]
    return r.get("start") or DATA[r["coin"]]["start"]


def data_path(run: str) -> Path:
    r = COINS[run]
    return DATA_LAYER / (r.get("data_file") or DATA[r["coin"]]["data"])


def outputs(run: str) -> Path:
    return MODEL / COINS[run]["outputs"]


def prefix(run: str) -> str:
    r = COINS[run]
    return r.get("prefix") or r["coin"]


def regimes_name(run: str) -> str:
    return f"{prefix(run)}_regimes"


def split_file(run: str) -> Path | None:
    f = COINS[run].get("split_file")
    return MODEL / f if f else None


def members(run: str) -> list[str]:
    return COINS[run].get("members", [run])


def sets(run: str) -> list[str]:
    return COINS[run]["sets"]


def uses_forecaster(run: str) -> bool:
    return bool(COINS[run].get("forecaster", False))


def lime(run: str) -> bool:
    return bool(COINS[run].get("lime", True))


def rally(run: str) -> bool:
    """True for runs with the fourth regime, Rally (the mirror of Distress)."""
    return bool(COINS[run].get("rally", False))


def classes(run: str) -> list[str]:
    return RALLY_CLASSES if rally(run) else CLASSES


def team_seed(run: str) -> int | None:
    """The team-split seed of a team run (team_split.py), else None."""
    return COINS[run].get("team_seed")


def team_runs() -> list[str]:
    return [r for r in COINS if team_seed(r) is not None]


def within(mask: np.ndarray, days: int) -> np.ndarray:
    """True where a True of mask lies at most `days` positions before or after."""
    return np.convolve(mask.astype(int), np.ones(2 * days + 1, int), mode="same") > 0


def make_block_split() -> None:
    dates = pd.date_range(FIRST, LAST, name="date")
    n_blocks = -(-len(dates) // BLOCK_DAYS)
    rng = np.random.default_rng(SEED)
    n_val, n_test = round(SHARES["validation"] * n_blocks), round(SHARES["test"] * n_blocks)
    block_split = rng.permutation(np.array(["validation"] * n_val + ["test"] * n_test
                                           + ["train"] * (n_blocks - n_val - n_test)))
    block = np.arange(len(dates)) // BLOCK_DAYS
    split = block_split[block].astype(object)

    test, val = split == "test", split == "validation"
    split[(split == "train") & within(test | val, GAP_DAYS)] = "gap"
    split[val & within(test, GAP_DAYS)] = "gap"

    out = MODEL / "outputs" / "blocks90"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({"date": dates, "block": block, "split": split})
    df.to_csv(out / "split.csv", index=False, date_format="%Y-%m-%d")
    (out / "split_settings.json").write_text(json.dumps(
        {"first": FIRST, "last": LAST, "block_days": BLOCK_DAYS, "gap_days": GAP_DAYS,
         "shares": SHARES, "seed": SEED}, indent=2))

    print(f"{n_blocks} blocks of {BLOCK_DAYS} days: "
          + ", ".join(f"{s} {int((block_split == s).sum())}" for s in SHARES))
    print("Days per split:", df["split"].value_counts().to_dict())
    rows = []
    for c in ["btc", "eth", "ltc", "xmr"]:
        path = outputs(c) / f"{regimes_name(c)}.csv"
        if not path.exists():
            continue
        lab = pd.read_csv(path, parse_dates=["date"])
        m = lab.merge(df, on="date")
        for s in ["train", "validation", "test", "gap"]:
            g = m[m["split_y"] == s]
            rows.append({"coin": c, "split": s, "days": len(g), "switches": int(g["switch"].sum())})
    if rows:
        print(pd.DataFrame(rows).pivot(index="coin", columns="split", values=["days", "switches"]).to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--make-block-split", action="store_true", help="write outputs/blocks90/split.csv")
    args = parser.parse_args()
    if args.make_block_split:
        make_block_split()
    else:
        for r in COINS:
            print(f"{r:14s} {label(r):22s} sets {', '.join(sets(r)):18s} outputs {COINS[r]['outputs']}")


if __name__ == "__main__":
    main()
