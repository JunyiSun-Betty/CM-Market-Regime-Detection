"""Shared test for all regime models (version 2, 29 Dec 2026, follows the team's combiner plan).

Two questions, answered with prices only and never with a model's own labels:
    "volatile": when a model says HIGH, are the coin's next 20 days really volatile?   (needs the column p_high_vol)
    "up":       when a model says BULL, does the coin really rise over the next 20 days? (needs the column p_bull)

    from team_test import run_test, ranking
    results = run_test({"Paper 2": "paper2_output_team_split.csv"},
                       prices="data/team_prices.csv", split="data_split_90_days.csv")
    ranking(results)

Every model is scored on the same days, against the same truth and with the same numbers.
Each model file needs one row per day, coin and seed: date, coin, seed and the probability (0 to 1).
"""

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss, f1_score, roc_auc_score

# Settings: they must be the same for all models.
HORIZON = 20            # the truth looks at the next 20 days
PAST_WINDOW = 30        # the simple rules look at the last 30 days
DAYS_PER_YEAR = 365     # crypto trades every day
BENCHMARK = "Benchmark (own volatility)"        # "volatile last month means volatile next month"
DIRECTION_RULE = "Simple rule (last 30 days)"   # "up last month means up next month"
NAMES = {"volatile": {"column": "p_high_vol", "rule": BENCHMARK, "yes": "HIGH", "no": "CALM", "what": "vol", "truth": "truly volatile share"},
         "up": {"column": "p_bull", "rule": DIRECTION_RULE, "yes": "BULL", "no": "BEAR", "what": "return", "truth": "truly rising share"}}


def read(table):
    """Accept a CSV path or a DataFrame."""
    return table if isinstance(table, pd.DataFrame) else pd.read_csv(table, parse_dates=["date"])


def coin_volatility(close, split):
    """Per day: the coin's volatility and return over the past 30 and the next 20 days, and whether the day is scored."""
    every_day = pd.date_range(close.index.min(), close.index.max())
    returns = np.log(close.dropna()).diff().reindex(every_day)
    back = returns.rolling(PAST_WINDOW, min_periods=PAST_WINDOW - 4)
    ahead = returns[::-1].rolling(HORIZON, min_periods=HORIZON - 3)
    year = np.sqrt(DAYS_PER_YEAR)
    table = pd.DataFrame({"past": back.std() * year, "next": ahead.std()[::-1].shift(-1) * year,
                          "past_return": back.sum(), "next_return": ahead.sum()[::-1].shift(-1)}).reindex(split.index)
    # Score a day only if its next 20 days are in the same block, so the truth never uses days of another set.
    table["scored"] = (split["block"].shift(-HORIZON) == split["block"]) & table["next"].notna()
    return table


def truth_and_rule(facts, train, question):
    """The truth (0 or 1), the simple rule as a probability, and the measured outcome. Limits come from training days."""
    if question == "volatile":
        truth = facts["next"] > facts.loc[train & facts["scored"], "next"].median()
        rule = facts["past"] / (facts["past"] + facts.loc[train, "past"].median())      # above 0.5 = above its usual level
        return truth.astype(int), rule, facts["next"]
    strength = facts["past_return"] / (facts["past"] * np.sqrt(PAST_WINDOW / DAYS_PER_YEAR))
    return (facts["next_return"] > 0).astype(int), pd.Series(norm.cdf(strength), index=facts.index).where(strength.notna()), facts["next_return"]


def scores(p, truth, outcome, block, names):
    """The shared numbers for one model on one set of days. Yes means p > 0.5."""
    yes = (p > 0.5).astype(int)
    after_yes, after_no = outcome[yes == 1].mean(), outcome[yes == 0].mean()
    switches = ((yes != yes.shift()) & (block == block.shift())).sum()
    return {"macro F1": f1_score(truth, yes, average="macro", zero_division=0),
            "accuracy": accuracy_score(truth, yes), "balanced accuracy": balanced_accuracy_score(truth, yes),
            "AUC": roc_auc_score(truth, p) if truth.nunique() == 2 else np.nan,
            "Brier": brier_score_loss(truth, p),
            f"{names['what']} after {names['yes']}": after_yes, f"{names['what']} after {names['no']}": after_no,
            "difference": after_yes - after_no, f"{names['yes']} share": yes.mean(), names["truth"]: truth.mean(),
            "switches per year": switches / (len(p) / DAYS_PER_YEAR), "days": len(p)}


def run_test(models, prices, split, sets=("validation", "test"), question="volatile"):
    """Score every model and the simple rule: one row per model, coin, set and seed.

    models: {"name": file}, prices: file with date and one column per coin, split: one of the data_split tables.
    """
    names = NAMES[question]
    split, prices = read(split).set_index("date"), read(prices).set_index("date")
    models = {name: read(file) for name, file in models.items()}
    rows = []
    for coin in prices.columns:
        facts = coin_volatility(prices[coin], split)
        for column in [c for c in split.columns if c.startswith("seed_")]:
            seed = int(column.replace("seed_", ""))
            truth, rule, outcome = truth_and_rule(facts, split[column] == "train", question)
            signals = {names["rule"]: rule}
            for name, table in models.items():
                own = table[(table["coin"] == coin) & (table["seed"] == seed)]
                if len(own):
                    signals[name] = own.set_index("date")[names["column"]].reindex(split.index)
            if len(signals) == 1:
                continue                                                    # no model covers this coin and seed

            covered = pd.DataFrame(signals).notna().all(axis=1)             # the same days for every model
            for part in sets:
                days = (split[column] == part) & facts["scored"] & covered
                for name, p in signals.items():
                    rows.append({"model": name, "coin": coin, "set": part, "seed": seed,
                                 **scores(p[days], truth[days], outcome[days], split.loc[days, "block"], names)})
    return pd.DataFrame(rows)


def ranking(results, part="test", by=("model",)):
    """Average over coins and seeds, best macro F1 first. Use by=("coin", "model") for one row per coin."""
    results = results[results["set"] == part]
    shares = [c for c in results.columns if c.endswith("share")]
    groups = results.groupby(list(by))
    table = groups[["macro F1", "accuracy", "AUC", "Brier", "difference"] + shares + ["switches per year"]].mean()
    table["AUC lowest-highest"] = groups["AUC"].agg(lambda x: f"{x.min():.2f}-{x.max():.2f}")
    rule = results[results["model"].isin([BENCHMARK, DIRECTION_RULE])].set_index(["coin", "seed"])["AUC"]
    if "model" in by:                                                       # in how many coin-and-seed pairs is the model better?
        wins = results.set_index(["coin", "seed"]).assign(rule=rule).eval("won = AUC > rule").reset_index().groupby(list(by))["won"]
        table["AUC better than rule"] = wins.sum().astype(str) + " of " + wins.size().astype(str)
    order = [c for c in by if c != "model"] + ["macro F1"]
    table = table.sort_values(order, ascending=[True] * (len(order) - 1) + [False])
    for column in ["accuracy"] + shares:
        table[column] = table[column].map("{:.0%}".format)
    table["difference"] = table["difference"].map(lambda x: "–" if pd.isna(x) else f"{x * 100:+.0f} pts")
    table["switches per year"] = table["switches per year"].map("{:.0f}".format)
    return table.round({"macro F1": 2, "AUC": 2, "Brier": 3})
