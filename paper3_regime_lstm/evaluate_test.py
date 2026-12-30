"""Step 4: pick the final model on validation, evaluate it once on the test set, explain it with LIME.

Selection rule (fixed before the test set is used, see README):
  Among all (feature set, lambda) configurations trained in step 3, keep those whose
  mean validation macro-F1 is at least (persistence macro-F1 - MACRO_F1_MARGIN).
  Pick the one with the highest mean validation switch_f1.
  If none qualifies, pick the highest mean validation macro-F1 and say so.

Test evaluation (2024-01-01 onward):
- The 5 seeds of the chosen configuration are retrained exactly as in step 3
  (train_one: same seeds, best epoch by validation macro-F1). Their validation
  scores are checked against step 3's runs.csv, so these are the same models.
- Metrics as in step 3 (macro-F1 over classes present; the test has no Distress),
  mean and std over seeds, next to the persistence baseline.
- The seed with the best validation macro-F1 is used for the confusion matrix,
  the plot, and LIME.

LIME (paper Section 4.1.2 / Table 8): every test window is explained for each class
with lime's RecurrentTabularExplainer (quartile discretisation, 5,000 perturbations).
For each window and class, features are ranked by |weight| (1 = most influential);
the ranks are averaged over the test set.

Usage (from the repo root, after train_lstm.py for both feature sets):
    python paper3_regime_lstm/evaluate_test.py --coin eth
    python paper3_regime_lstm/evaluate_test.py --coin eth --no-lime    # skip LIME (a few minutes)
    python paper3_regime_lstm/evaluate_test.py --coin pooled --no-lime
Writes step4_test/ in the coin's output folder. The pooled model is also scored on each
coin's own test days (test_runs_by_coin.csv), and its plots are made per coin.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix

import config
from train_lstm import CLASSES, SEEDS, classes_of, metrics, predict_proba, prob_metrics, train_one

FEATURE_SETS = ["base", "regime"]          # --sets overrides
MACRO_F1_MARGIN = 0.02


def select_config(base_dir: Path, yva: np.ndarray, prev_va: np.ndarray, sets: list[str],
                  classes: list[str] = CLASSES) -> tuple[pd.DataFrame, pd.Series, str]:
    """Apply the selection rule to the step-3 validation results of both feature sets."""
    frames = []
    for fs in sets:
        runs = pd.read_csv(base_dir / f"step3_training_{fs}" / "runs.csv")
        frames.append(runs.assign(features=fs))
    runs = pd.concat(frames)
    # One row per configuration: mean validation scores over the 5 seeds
    table = (runs.groupby(["features", "lambda"])[["macro_f1", "switch_f1", "switch_recall",
                                                   "switch_precision", "false_switch"]]
             .mean().reset_index())

    floor = metrics(yva, prev_va, prev_va, classes)["macro_f1"] - MACRO_F1_MARGIN
    table["eligible"] = table["macro_f1"] >= floor
    if table["eligible"].any():
        chosen = table[table["eligible"]].sort_values("switch_f1", ascending=False).iloc[0]
        why = (f"highest mean validation switch_f1 among configurations with "
               f"macro-F1 >= {floor:.3f} (persistence - {MACRO_F1_MARGIN})")
    else:
        chosen = table.sort_values("macro_f1", ascending=False).iloc[0]
        why = (f"no configuration reached macro-F1 >= {floor:.3f}; "
               f"fell back to the highest mean validation macro-F1")
    return table, chosen, why


def plot_test(coin: str, regimes_csv: Path, dates: np.ndarray, y: np.ndarray, pred: np.ndarray,
              path: Path, classes: list[str] = CLASSES) -> None:
    """Test-period price coloured by true regime (top) and predicted regime (bottom)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Close price per target date, from the step-1 output
    prices = pd.read_csv(regimes_csv, parse_dates=["date"]).set_index("date")["close"]
    d = pd.to_datetime(dates)
    close = prices.reindex(d).to_numpy()
    colors = ["#2e7d32", "#f9a825", "#c62828", "#1565c0"]  # same colours as label_regimes.py

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), dpi=150, sharex=True)
    for ax, labels, title in ((axes[0], y, "Defined regimes"), (axes[1], pred, "Predicted regimes")):
        ax.plot(d, close, color="#9e9e9e", lw=0.4, zorder=0)
        for g, c in enumerate(classes):
            ax.scatter(d, np.where(labels == g, close, np.nan), s=3, color=colors[g], label=c)
        ax.set_yscale("log")
        ax.set_ylabel(f"{config.label(coin)} close (log scale)")
        ax.set_title(title)
        ax.legend(markerscale=5, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def lime_ranks(model, X_train: np.ndarray, X_test: np.ndarray, input_names: list[str],
               n_samples: int, classes: list[str] = CLASSES) -> pd.DataFrame:
    """Average |weight| rank of every (input, day) for each class over the test windows."""
    from lime.lime_tabular import RecurrentTabularExplainer

    explainer = RecurrentTabularExplainer(
        X_train, feature_names=input_names, class_names=classes,
        discretize_continuous=True, random_state=0)
    names = explainer.feature_names          # e.g. "log_return_t-2", ..., "regime_Low_t-0"
    n_feat = len(names)

    def predict(x3d: np.ndarray) -> np.ndarray:
        # LIME hands back windows in the (n, days, inputs) shape the LSTM expects
        return predict_proba(model, torch.tensor(x3d, dtype=torch.float32))

    rank_sum = np.zeros((len(classes), n_feat))
    for i, row in enumerate(X_test):
        exp = explainer.explain_instance(row, predict, labels=tuple(range(len(classes))),
                                         num_features=n_feat, num_samples=n_samples)
        for g in range(len(classes)):
            # as_map gives (feature index, weight); sort by |weight|, rank 1 = largest
            order = sorted(exp.as_map()[g], key=lambda fw: -abs(fw[1]))
            for rank, (f, _) in enumerate(order, start=1):
                rank_sum[g, f] += rank
        if (i + 1) % 100 == 0:
            print(f"  LIME {i + 1}/{len(X_test)}", flush=True)
    ranks = pd.DataFrame((rank_sum / len(X_test)).T, index=names, columns=classes)
    ranks.index.name = "input"
    return ranks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--coin", choices=list(config.COINS), default="btc")
    parser.add_argument("--out", default=None, help="base output folder (default: from runs.json)")
    parser.add_argument("--sets", nargs="+", default=FEATURE_SETS,
                        help="feature sets to select among; other than the default, results go to "
                             "step4_test_<sets joined by _>")
    parser.add_argument("--no-lime", action="store_true")
    parser.add_argument("--lime-samples", type=int, default=5000)
    args = parser.parse_args()
    base_dir = Path(args.out or config.outputs(args.coin))
    pooled = len(config.members(args.coin)) > 1
    out = base_dir / ("step4_test" if args.sets == FEATURE_SETS else "step4_test_" + "_".join(args.sets))
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)

    # 1. Select the configuration on validation only (same validation targets in both sets)
    base = np.load(base_dir / "lstm_dataset_base.npz")
    classes = classes_of(base)
    labels = list(range(len(classes)))
    table, chosen, why = select_config(base_dir, base["y_validation"], base["prev_validation"], args.sets,
                                       classes)
    fs, lam = chosen["features"], float(chosen["lambda"])
    print(f"Chosen: features={fs}, lambda={lam} ({why})", flush=True)

    # 2. Retrain the 5 seeds of that configuration and check they match step 3
    data = dict(np.load(base_dir / f"lstm_dataset_{fs}.npz"))
    step3 = pd.read_csv(base_dir / f"step3_training_{fs}" / "runs.csv")
    step3 = step3[step3["lambda"] == lam].set_index("seed")
    Xte = torch.tensor(data["X_test"])
    yte, prev_te = data["y_test"], data["prev_test"]

    rows, coin_rows, models = [], [], {}
    for seed in SEEDS:
        model, best, _ = train_one(data, lam, seed)
        same = (best["epoch"] == step3.loc[seed, "epoch"]
                and np.isclose(best["macro_f1"], step3.loc[seed, "macro_f1"]))
        proba = predict_proba(model, Xte)
        pred = proba.argmax(1)
        p_switch = 1 - proba[np.arange(len(proba)), prev_te]      # P(tomorrow differs from today)
        test_m = {**metrics(yte, pred, prev_te, classes), **prob_metrics(yte, prev_te, p_switch)}
        if pooled:
            for c in config.members(args.coin):
                m = data["coin_test"] == c
                coin_rows.append({"coin": c, "seed": seed,
                                  **{f"test_{k}": v for k, v in {**metrics(yte[m], pred[m], prev_te[m]),
                                                    **prob_metrics(yte[m], prev_te[m], p_switch[m])}.items()}})
        rows.append({"seed": seed, "val_macro_f1": best["macro_f1"], "matches_step3": same,
                     **{f"test_{k}": v for k, v in test_m.items()}})
        models[seed] = model
        print(f"seed {seed}: val macro-F1 {best['macro_f1']:.3f} (matches step 3: {same})  "
              f"test macro-F1 {test_m['macro_f1']:.3f}  test switch F1 {test_m['switch_f1']:.3f}",
              flush=True)
    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(out / "test_runs.csv", index=False)
    if pooled:
        pd.DataFrame(coin_rows).to_csv(out / "test_runs_by_coin.csv", index=False)

    # 3. Summary: mean/std over seeds vs persistence; confusion matrix of the best-validation seed
    test_cols = [c for c in per_seed.columns if c.startswith("test_")]
    persistence = {**metrics(yte, prev_te, prev_te, classes),
                   **prob_metrics(yte, prev_te, np.zeros(len(yte)))}   # P(switch) = 0
    summary = pd.DataFrame({
        "LSTM mean": per_seed[test_cols].mean().to_numpy(),
        "LSTM std": per_seed[test_cols].std().to_numpy(),
        "persistence": [persistence[c.removeprefix("test_")] for c in test_cols],
    }, index=[c.removeprefix("test_") for c in test_cols]).round(3)

    best_seed = int(per_seed.sort_values("val_macro_f1", ascending=False).iloc[0]["seed"])
    model = models[best_seed]
    pred = predict_proba(model, Xte).argmax(1)
    cm = pd.DataFrame(confusion_matrix(yte, pred, labels=labels),
                      index=[f"true {c}" for c in classes], columns=[f"pred {c}" for c in classes])
    cm_pers = pd.DataFrame(confusion_matrix(yte, prev_te, labels=labels),
                           index=cm.index, columns=cm.columns)

    lines = [
        "Selection on validation (mean over 5 seeds):", table.round(3).to_string(index=False), "",
        f"Chosen: features={fs}, lambda={lam}", f"Rule: {why}", "",
        f"Test set: {len(yte)} days, {data['date_test'][0]} to {data['date_test'][-1]}, "
        f"{int((yte != prev_te).sum())} switches, classes present: "
        f"{', '.join(classes[g] for g in sorted(set(yte.tolist())))}", "",
        "Test metrics (LSTM: mean and std over 5 seeds):", summary.to_string(), "",
        f"Confusion matrix, seed {best_seed} (best validation macro-F1):", cm.to_string(), "",
        "Persistence confusion matrix:", cm_pers.to_string(),
    ]
    torch.save(model.state_dict(), out / f"lstm_{fs}_lambda_{lam}_seed_{best_seed}.pt")
    ids = {"coin": data["coin_test"]} if pooled else {}
    pd.DataFrame({**ids, "date": data["date_test"], "true": [classes[g] for g in yte],
                  "today": [classes[g] for g in prev_te], "pred": [classes[g] for g in pred]}
                 ).to_csv(out / "test_predictions.csv", index=False)
    for c in config.members(args.coin):
        m = data["coin_test"] == c if pooled else np.ones(len(yte), dtype=bool)
        folder = config.outputs(c) if pooled else base_dir
        plot_test(c, folder / f"{config.regimes_name(c)}.csv", data["date_test"][m], yte[m], pred[m],
                  out / (f"test_regimes_{c}.png" if pooled else "test_regimes.png"), classes)

    # 4. LIME on every test window with the best-validation seed
    if not args.no_lime:
        print("Running LIME on the test set ...", flush=True)
        ranks = lime_ranks(model, data["X_train"], data["X_test"],
                           [str(n) for n in data["input_names"]], args.lime_samples, classes)
        ranks.round(2).to_csv(out / "lime_average_rank.csv")
        lines += ["", "LIME: 10 most influential inputs per class (average rank over test windows, "
                      "1 = most influential):"]
        for c in classes:
            top = ranks[c].sort_values().head(10)
            lines += [f"  {c}: " + ", ".join(f"{n} ({r:.1f})" for n, r in top.items())]

    text = "\n".join(lines)
    (out / "test_summary.txt").write_text(text + "\n", encoding="utf-8")
    (out / "selection.json").write_text(json.dumps(
        {"features": fs, "lambda": lam, "rule": why, "best_seed": best_seed,
         "macro_f1_margin": MACRO_F1_MARGIN}, indent=2))
    print(text)


if __name__ == "__main__":
    main()
