"""Step 3: train the regime-forecasting LSTM (paper Fig. 2 / Table 3) for each lambda.

Model:   LSTM(18 units, ReLU cell activation) on 3 days x 3 features
         -> Dense(18, ReLU) -> Dropout(0.4) -> Dense(3, softmax)
         (Dense(4) in runs with the Rally regime; the classes are saved in the npz)
Train:   Adam, lr 3e-4, batch 32, 100 epochs, cross-entropy weighted per sample by
         the Eq. 2 weights from build_dataset.py.
Runs:    lambda in {0, 0.25, 0.5, 0.75, 1} x 5 seeds. Each run keeps the epoch with
         the best validation macro-F1. The test set is NOT used here.

Validation metrics
- macro_f1:         macro-averaged F1 over the classes that occur in the true labels
                    (the test period has no Distress, so it would otherwise score 0)
- f1_Low / f1_High / f1_Distress: per-class F1 (NaN when the class does not occur)
- accuracy
- switch_recall:    share of true switch days (target regime != today's regime)
                    where the model predicted the new regime correctly
- switch_precision: share of predicted switches (prediction != today's regime)
                    that were correct (the regime did switch, to that regime)
- switch_f1:        F1 of the two above; 0 for a model that never predicts a switch
- false_switch:     share of non-switch days where the model predicted a change
- baseline "persistence" = predict that tomorrow's regime equals today's.

Keras' LSTM(activation="relu") replaces the cell's tanh with ReLU; PyTorch's nn.LSTM
always uses tanh, so the cell is written out here to match the paper.

Usage (from the repo root, after build_dataset.py for that feature set):
    python paper3_regime_lstm/train_lstm.py --coin eth --features base
    python paper3_regime_lstm/train_lstm.py --coin eth --features regime
    python paper3_regime_lstm/train_lstm.py --coin pooled --features regime    (after build_dataset.py --coin pooled)
--jobs N trains N runs at the same time; every run sets its own seed, so the results are
the same as with --jobs 1.
In the coin's output folder (runs.json), reads outputs/lstm_dataset_<features>.npz, writes outputs/step3_training_<features>/.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch import nn

import config

CLASSES = ["Low", "High", "Distress"]
LAMBDAS = [0.0, 0.25, 0.5, 0.75, 1.0]
SEEDS = [0, 1, 2, 3, 4]
HIDDEN = 18
DROPOUT = 0.4
LR = 3e-4
BATCH = 32
EPOCHS = 100


class ReLULSTM(nn.Module):
    """Single-layer LSTM whose candidate and output activations are ReLU (Keras style)."""

    def __init__(self, n_in: int, n_hidden: int):
        super().__init__()
        self.n_hidden = n_hidden
        self.x2g = nn.Linear(n_in, 4 * n_hidden)
        self.h2g = nn.Linear(n_hidden, 4 * n_hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        h = x.new_zeros(b, self.n_hidden)
        c = x.new_zeros(b, self.n_hidden)
        for t in range(x.shape[1]):
            i, f, g, o = (self.x2g(x[:, t]) + self.h2g(h)).chunk(4, dim=1)
            i, f, o = torch.sigmoid(i), torch.sigmoid(f + 1.0), torch.sigmoid(o)  # forget bias 1, as Keras
            c = f * c + i * torch.relu(g)
            h = o * torch.relu(c)
        return h  # last time step only


class RegimeLSTM(nn.Module):
    def __init__(self, n_features: int, n_classes: int = 3):
        super().__init__()
        self.lstm = ReLULSTM(n_features, HIDDEN)
        self.head = nn.Sequential(
            nn.Linear(HIDDEN, HIDDEN), nn.ReLU(), nn.Dropout(DROPOUT), nn.Linear(HIDDEN, n_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.lstm(x))  # logits; softmax is applied in the loss / at predict


def classes_of(data) -> list[str]:
    """The regime classes of a dataset (npz); datasets built before the Rally option have 3."""
    return [str(c) for c in data["classes"]] if "classes" in data else CLASSES


def metrics(y: np.ndarray, pred: np.ndarray, prev: np.ndarray, classes: list[str] = CLASSES) -> dict:
    sw = y != prev            # true switch days: tomorrow's regime differs from today's
    pred_sw = pred != prev    # days on which the model predicts a change
    # A correct switch call: a change was predicted and it is the right new regime.
    # (pred == y and pred != prev imply y != prev, so every hit is a true switch day.)
    hits = int((pred_sw & (pred == y)).sum())
    n_sw, n_pred_sw = int(sw.sum()), int(pred_sw.sum())

    # Macro-F1 only over classes that actually occur in y; an absent class
    # (Distress in the test period) would otherwise add an F1 of 0 to the average.
    present = sorted(np.unique(y).tolist())
    per_class = f1_score(y, pred, labels=list(range(len(classes))), average=None, zero_division=0)

    out = {
        "macro_f1": f1_score(y, pred, labels=present, average="macro", zero_division=0),
        "accuracy": accuracy_score(y, pred),
        "switch_recall": hits / n_sw if n_sw else float("nan"),
        # Undefined (NaN) when the model never predicts a switch, e.g. persistence
        "switch_precision": hits / n_pred_sw if n_pred_sw else float("nan"),
        # 2*hits / (true + predicted switches): equals the F1 of recall and precision,
        # and is 0 rather than NaN when no switch is predicted
        "switch_f1": 2 * hits / (n_sw + n_pred_sw) if (n_sw + n_pred_sw) else float("nan"),
        "false_switch": float((pred[~sw] != prev[~sw]).mean()),
    }
    for g, c in enumerate(classes):
        out[f"f1_{c}"] = float(per_class[g]) if (y == g).any() else float("nan")
    return out


def prob_metrics(y: np.ndarray, prev: np.ndarray, p_switch: np.ndarray) -> dict:
    """Measures of P(switch) that do not depend on argmax.
    top3n_switches: true switches among the 3*n days with the highest P(switch), n = number
                    of true switches (ties broken by date order)
    brier_switch:   mean squared error of P(switch) against the 0/1 switch indicator"""
    sw = (y != prev).astype(float)
    n = int(sw.sum())
    top = np.argsort(-p_switch, kind="stable")[:3 * n]
    return {"top3n_switches": int(sw[top].sum()), "brier_switch": float(np.mean((p_switch - sw) ** 2))}


def predict_proba(model: nn.Module, X: torch.Tensor) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return torch.softmax(model(X), dim=1).numpy()


def train_one(data, lam: float, seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    Xtr = torch.tensor(data["X_train"])
    ytr = torch.tensor(data["y_train"], dtype=torch.long)
    wtr = torch.tensor(data[f"w_train_lambda_{lam}"])
    Xva = torch.tensor(data["X_validation"])
    yva, prev_va = data["y_validation"], data["prev_validation"]
    classes = classes_of(data)

    model = RegimeLSTM(Xtr.shape[2], len(classes))
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    ce = nn.CrossEntropyLoss(reduction="none")
    rng = np.random.default_rng(seed)
    history, best, best_state = [], None, None
    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = rng.permutation(len(Xtr))
        total = 0.0
        for start in range(0, len(order), BATCH):
            idx = order[start:start + BATCH]
            loss = (ce(model(Xtr[idx]), ytr[idx]) * wtr[idx]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        pred = predict_proba(model, Xva).argmax(1)
        m = metrics(yva, pred, prev_va, classes)
        history.append({"epoch": epoch, "train_loss": total / len(Xtr), **m})
        if best is None or m["macro_f1"] > best["macro_f1"]:
            best = {"epoch": epoch, **m}
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, best, pd.DataFrame(history)


def run_job(job: tuple) -> tuple:
    """One (lambda, seed) run; a top-level function so worker processes can call it."""
    data_path, lam, seed = job
    torch.set_num_threads(1)
    return (lam, seed, *train_one(dict(np.load(data_path)), lam, seed))


def main() -> None:
    parser = argparse.ArgumentParser()
    # --features picks the dataset and output folder; --data / --out override them
    parser.add_argument("--features", choices=["base", "regime", "mech"], default="base")
    parser.add_argument("--coin", choices=list(config.COINS), default="btc")
    parser.add_argument("--data", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    data_path = args.data or config.outputs(args.coin) / f"lstm_dataset_{args.features}.npz"
    out = Path(args.out or config.outputs(args.coin) / f"step3_training_{args.features}")
    (out / "models").mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)

    data = dict(np.load(data_path))
    yva, prev_va = data["y_validation"], data["prev_validation"]
    Xva = torch.tensor(data["X_validation"])
    classes = classes_of(data)
    labels = list(range(len(classes)))

    rows, curves, best_per_lambda = [], [], {}
    jobs = [(str(data_path), lam, seed) for lam in LAMBDAS for seed in SEEDS]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for lam, seed, model, best, hist in pool.map(run_job, jobs):     # keeps the job order
            rows.append({"lambda": lam, "seed": seed, **best})
            curves.append(hist.assign(**{"lambda": lam, "seed": seed}))
            print(f"lambda={lam:<4} seed={seed} best epoch {best['epoch']:>3}  "
                  f"macroF1 {best['macro_f1']:.3f}  switch recall {best['switch_recall']:.3f}  "
                  f"switch F1 {best['switch_f1']:.3f}  "
                  f"false switch {best['false_switch']:.3f}", flush=True)
            if lam not in best_per_lambda or best["macro_f1"] > best_per_lambda[lam][1]["macro_f1"]:
                best_per_lambda[lam] = (seed, best, model)

    runs = pd.DataFrame(rows)
    runs.to_csv(out / "runs.csv", index=False)
    pd.concat(curves).to_csv(out / "training_curves.csv", index=False)

    # Mean and std over seeds for each lambda; per-class F1 is left to runs.csv
    cols = ["macro_f1", "accuracy", "switch_recall", "switch_precision", "switch_f1",
            "false_switch", "epoch"]
    agg = runs.groupby("lambda")[cols]
    summary = agg.mean().round(3).add_suffix("_mean").join(agg.std().round(3).add_suffix("_std"))
    base = metrics(yva, prev_va, prev_va, classes)

    lines = [f"Dataset: {Path(data_path).name}", "",
             "Validation results (mean and std over 5 seeds, best epoch per run)", "",
             summary.to_string(), "",
             "Persistence baseline (tomorrow = today): " +
             ", ".join(f"{k} {v:.3f}" for k, v in base.items()), ""]

    for lam, (seed, best, model) in best_per_lambda.items():
        pred = predict_proba(model, Xva).argmax(1)
        cm = pd.DataFrame(confusion_matrix(yva, pred, labels=labels),
                          index=[f"true {c}" for c in classes],
                          columns=[f"pred {c}" for c in classes])
        lines += [f"Best seed for lambda={lam}: seed {seed}, epoch {best['epoch']}, "
                  f"macro-F1 {best['macro_f1']:.3f}", cm.to_string(), ""]
        torch.save(model.state_dict(), out / "models" / f"lstm_lambda_{lam}_seed_{seed}.pt")

    cm = pd.DataFrame(confusion_matrix(yva, prev_va, labels=labels),
                      index=[f"true {c}" for c in classes], columns=[f"pred {c}" for c in classes])
    lines += ["Persistence baseline confusion matrix", cm.to_string()]
    text = "\n".join(lines)
    (out / "validation_summary.txt").write_text(text + "\n", encoding="utf-8")
    (out / "config.json").write_text(json.dumps(
        {"dataset": Path(data_path).name, "n_inputs": int(data["X_train"].shape[2]),
         **({"classes": classes} if classes != CLASSES else {}),
         "hidden": HIDDEN, "dropout": DROPOUT, "lr": LR, "batch": BATCH, "epochs": EPOCHS,
         "lambdas": LAMBDAS, "seeds": SEEDS, "selection": "best validation macro-F1"}, indent=2))
    print(text)


if __name__ == "__main__":
    main()
