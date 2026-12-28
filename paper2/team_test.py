"""Shared test for all regime models (proposal for the team, 26 Dec 2026).

Question: when a model says HIGH, are the coin's next 20 days really volatile?
Every model is scored on the same days, against the same truth and with the same numbers.

    from team_test import run_test, ranking
    results = run_test({"Paper 2": "paper2_output_team_split.csv"},
                       prices="data/team_prices.csv", split="data_split_90_days.csv")
    ranking(results)

Each model file needs one row per day, coin and seed, with the columns: date, coin, seed, p_high_vol
(p_high_vol = the model's probability, 0 to 1, that the coin is in a high-volatility regime on that day).
"""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

# Settings: they must be the same for all models.
HORIZON = 20            # the truth looks at the next 20 days
PAST_WINDOW = 30        # the benchmark looks at the last 30 days
DAYS_PER_YEAR = 365     # crypto trades every day
BENCHMARK = "Benchmark (own volatility)"


def read(table):
    """Accept a CSV path or a DataFrame."""
    return table if isinstance(table, pd.DataFrame) else pd.read_csv(table, parse_dates=["date"])


def coin_volatility(close, split):
    """The coin's volatility over the past 30 and the next 20 days, and whether the day is scored."""
    every_day = pd.date_range(close.index.min(), close.index.max())
    returns = np.log(close.dropna()).diff().reindex(every_day)
    past = returns.rolling(PAST_WINDOW, min_periods=PAST_WINDOW - 4).std()
    following = returns[::-1].rolling(HORIZON, min_periods=HORIZON - 3).std()[::-1].shift(-1)
    table = pd.DataFrame({"past": past, "next": following}).reindex(split.index) * np.sqrt(DAYS_PER_YEAR)
    # Score a day only if its next 20 days are in the same block, so the truth never uses days of another set.
    table["scored"] = (split["block"].shift(-HORIZON) == split["block"]) & table["next"].notna()
    return table


def scores(p, truth, next_vol):
    """The shared numbers for one model on one set of days. HIGH means p > 0.5."""
    high = (p > 0.5).astype(int)
    vol_high, vol_calm = next_vol[high == 1].mean(), next_vol[high == 0].mean()
    return {"macro F1": f1_score(truth, high, average="macro", zero_division=0),
            "accuracy": accuracy_score(truth, high),
            "AUC": roc_auc_score(truth, p) if truth.nunique() == 2 else np.nan,
            "vol after HIGH": vol_high, "vol after CALM": vol_calm, "difference": vol_high - vol_calm,
            "HIGH share": high.mean(), "truly volatile share": truth.mean(), "days": len(p)}


def run_test(models, prices, split, sets=("validation", "test")):
    """Score every model and the benchmark: one row per model, coin, set and seed.

    models: {"name": file}, prices: file with date and one column per coin, split: one of the data_split tables.
    """
    split, prices = read(split).set_index("date"), read(prices).set_index("date")
    models = {name: read(file) for name, file in models.items()}
    rows = []
    for coin in prices.columns:
        vol = coin_volatility(prices[coin], split)
        for column in [c for c in split.columns if c.startswith("seed_")]:
            seed = int(column.replace("seed_", ""))
            train = split[column] == "train"

            # "Volatile" = above the median of the training days, so validation and test stay unseen.
            truth = (vol["next"] > vol.loc[train & vol["scored"], "next"].median()).astype(int)
            usual = vol.loc[train, "past"].median()
            signals = {BENCHMARK: vol["past"] / (vol["past"] + usual)}      # above 0.5 = above its usual level
            for name, table in models.items():
                own = table[(table["coin"] == coin) & (table["seed"] == seed)]
                if len(own):
                    signals[name] = own.set_index("date")["p_high_vol"].reindex(split.index)
            if len(signals) == 1:
                continue                                                    # no model covers this coin and seed

            covered = pd.DataFrame(signals).notna().all(axis=1)             # the same days for every model
            for part in sets:
                days = (split[column] == part) & vol["scored"] & covered
                for name, p in signals.items():
                    rows.append({"model": name, "coin": coin, "set": part, "seed": seed,
                                 **scores(p[days], truth[days], vol.loc[days, "next"])})
    return pd.DataFrame(rows)


def ranking(results, part="test", by=("model",)):
    """Average over coins and seeds, best macro F1 first. Use by=("coin", "model") for one row per coin."""
    groups = results[results["set"] == part].groupby(list(by))
    table = groups[["macro F1", "accuracy", "AUC", "difference", "HIGH share", "truly volatile share"]].mean()
    table["AUC lowest-highest"] = groups["AUC"].agg(lambda x: f"{x.min():.2f}-{x.max():.2f}")
    order = [c for c in by if c != "model"] + ["macro F1"]
    table = table.sort_values(order, ascending=[True] * (len(order) - 1) + [False])
    for column in ["accuracy", "HIGH share", "truly volatile share"]:
        table[column] = table[column].map("{:.0%}".format)
    table["difference"] = table["difference"].map(lambda x: "–" if pd.isna(x) else f"{x * 100:+.0f} pts")
    return table.round({"macro F1": 2, "AUC": 2})
