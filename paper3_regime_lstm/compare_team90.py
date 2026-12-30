"""Tomorrow's regime on the team's 90-day split: persistence, forecaster and regime LSTM, 4 coins x 7 seeds.

For every team run (team_split.py) and for the validation and test samples (a sample belongs to the
set of its target day t+1, as everywhere in Paper 3), against tomorrow's regime (Low, High,
Distress, Rally; labels with that seed's training cutoffs):
- macro-F1 over the classes present, per-class F1 of Distress and Rally;
- switches caught (the right new regime) and false switches (a change predicted on a day without one);
- top 3n and Brier score of P(switch).
Persistence predicts that tomorrow equals today (P(switch) = 0). The forecaster is the one chosen on
validation (forecaster.py); the LSTM is the regime LSTM chosen on validation, its best-validation seed
(the model of export_team90.py).

Writes outputs/team90/coin_comparison_team90.csv (one row per coin, seed, set and model) and
coin_comparison_team90.txt (mean and range over the 7 seeds, totals of switches, regime counts).

Usage (from the repo root, after run.py --team90, which also calls this script):
    python paper3_regime_lstm/compare_team90.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

import config
from export_team90 import lstm_model
from team_split import OUT
from train_lstm import classes_of, metrics, predict_proba, prob_metrics

SETS = ["validation", "test"]
MODELS = ["Persistence", "Forecaster", "LSTM"]


def scores(y: np.ndarray, prev: np.ndarray, p: np.ndarray, classes: list[str]) -> dict:
    pred = p.argmax(1)
    p_switch = 1 - p[np.arange(len(p)), prev]
    m = {**metrics(y, pred, prev, classes), **prob_metrics(y, prev, p_switch)}
    sw = y != prev
    return {"macro_f1": m["macro_f1"], "f1_Distress": m.get("f1_Distress"), "f1_Rally": m.get("f1_Rally"),
            "switches": int(sw.sum()), "caught": int(((pred != prev) & (pred == y)).sum()),
            "false": int((pred[~sw] != prev[~sw]).sum()), "top3n": m["top3n_switches"],
            "brier": m["brier_switch"]}


def run_rows(run: str) -> tuple[list[dict], list[dict]]:
    folder = config.outputs(run)
    base = dict(np.load(folder / "lstm_dataset_base.npz"))
    classes = classes_of(base)
    mech = pd.read_csv(folder / f"mechanical_{config.prefix(run)}.csv", parse_dates=["date"]).set_index("date")
    found = lstm_model(run)
    rows, counts = [], []
    ident = {"coin": config.COINS[run]["coin"], "seed": config.team_seed(run)}
    for s in SETS:
        y, prev = base[f"y_{s}"], base[f"prev_{s}"]
        made_on = pd.to_datetime(base[f"date_{s}"]) - pd.Timedelta(days=1)
        probs = {"Persistence": np.eye(len(classes))[prev],
                 "Forecaster": mech.loc[made_on, [f"P_{c}" for c in classes]].to_numpy()}
        if found is not None:
            model, data = found
            if not (data[f"date_{s}"] == base[f"date_{s}"]).all():
                raise AssertionError(f"{run}: regime and base datasets have different {s} samples")
            probs["LSTM"] = predict_proba(model, torch.tensor(data[f"X_{s}"]))
        for name, p in probs.items():
            rows.append({**ident, "set": s, "model": name, **scores(y, prev, p, classes)})
        counts.append({**ident, "set": s, **{c: int((y == g).sum()) for g, c in enumerate(classes)},
                       "switches": int((y != prev).sum())})
    return rows, counts


def summary(table: pd.DataFrame, counts: pd.DataFrame) -> str:
    lines = ["Tomorrow's regime on the team's 90-day split (team_split.py): 4 coins x 7 seeds.",
             "Mean over seeds; macro-F1 range in brackets. Caught / false / switches: totals over the 7 seeds.",
             "Forecaster: chosen variant per seed. LSTM: regime LSTM chosen on validation, best-validation seed.", ""]
    for s in SETS:
        t = table[table["set"] == s]
        rows = []
        for (coin, model), g in t.groupby(["coin", "model"], sort=False):
            rows.append({"coin": coin, "model": model,
                         "macro-F1": f"{g['macro_f1'].mean():.3f} ({g['macro_f1'].min():.3f}-{g['macro_f1'].max():.3f})",
                         "F1 Distress": round(g["f1_Distress"].mean(), 3), "F1 Rally": round(g["f1_Rally"].mean(), 3),
                         "caught / false / switches": f"{g['caught'].sum()} / {g['false'].sum()} / {g['switches'].sum()}",
                         "top 3n": round(g["top3n"].mean(), 1), "Brier": round(g["brier"].mean(), 4)})
        lines += [f"{s.capitalize()} days:", pd.DataFrame(rows).to_string(index=False), ""]
        tot = t.groupby("model", sort=False)[["caught", "false", "switches"]].sum()
        lines += ["All coins: " + "; ".join(f"{m} {r.caught} caught, {r.false} false of {r.switches}"
                                            for m, r in tot.iterrows()), ""]
    c = counts.groupby(["set", "coin"]).mean(numeric_only=True).drop(columns="seed").round(0).astype(int)
    lines += ["Target days per regime and switches (mean over seeds):", c.to_string()]
    return "\n".join(lines)


def main() -> None:
    rows, counts = [], []
    for run in config.team_runs():
        r, c = run_rows(run)
        rows += r
        counts += c
    table, counts = pd.DataFrame(rows), pd.DataFrame(counts)
    if "LSTM" not in set(table["model"]):
        print("LSTM not scored: no run has step4_test_regime/ yet")
    elif table.groupby(["coin", "seed"])["model"].nunique().min() < len(MODELS):
        print("LSTM missing for some runs: the table shows only the runs that have it")
    table.to_csv(OUT / "coin_comparison_team90.csv", index=False, float_format="%.4f")
    text = summary(table, counts)
    (OUT / "coin_comparison_team90.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
