"""Random block split shared by all models.

The sample is cut into consecutive blocks of days, and each block is randomly assigned to the
training, validation or test set. Running this file writes one split table per block length:

    python data_split.py

Each table has one row per day with the columns date, block and one column per seed.
"""

from pathlib import Path

import numpy as np
import pandas as pd

# Settings: they must be the same for all models.
START_DATE = "2017-11-04"
END_DATE = "2026-10-31"
BLOCK_LENGTHS = [30, 60, 90]    # days per block
SPLIT_SHARES = {"train": 0.60, "validation": 0.20, "test": 0.20}
SEEDS = [42, 1, 2, 3, 4, 21, 78]

OUTPUT_DIR = Path(__file__).resolve().parent


def random_block_split(dates, block_length, shares, seed):
    """Cut dates into consecutive blocks and assign each block randomly to one set.

    The seed makes the split repeatable. Days after the last complete block are not used.
    Returns one row per day with the columns date, block and set.
    """
    dates = pd.DatetimeIndex(dates)
    n_blocks = len(dates) // block_length
    n_train = round(shares["train"] * n_blocks)
    n_validation = round(shares["validation"] * n_blocks)

    # Shuffle the block numbers: the first ones are training, the next validation, the rest test.
    order = np.random.default_rng(seed).permutation(n_blocks)
    block_sets = np.array(["test"] * n_blocks, dtype=object)
    block_sets[order[:n_train]] = "train"
    block_sets[order[n_train:n_train + n_validation]] = "validation"

    # Every day gets the set of its block.
    block = np.repeat(np.arange(n_blocks), block_length)
    return pd.DataFrame({"date": dates[:len(block)], "block": block + 1, "set": block_sets[block]})


def split_table(dates, block_length, shares, seeds):
    """Combine the splits of all seeds in one table with one column per seed."""
    splits = {seed: random_block_split(dates, block_length, shares, seed) for seed in seeds}
    table = splits[seeds[0]][["date", "block"]].copy()
    for seed, split in splits.items():
        table[f"seed_{seed}"] = split["set"]
    return table


if __name__ == "__main__":
    all_dates = pd.date_range(START_DATE, END_DATE, freq="D")
    for length in BLOCK_LENGTHS:
        table = split_table(all_dates, length, SPLIT_SHARES, SEEDS)
        path = OUTPUT_DIR / f"data_split_{length}_days.csv"
        table.to_csv(path, index=False, date_format="%Y-%m-%d")

        # Show how many blocks each set contains.
        counts = table.drop_duplicates("block")[f"seed_{SEEDS[0]}"].value_counts()
        summary = ", ".join(f"{name} {counts[name]}" for name in SPLIT_SHARES)
        print(f"{path.name}: {table['block'].max()} blocks ({summary}), last day {table['date'].max().date()}")
