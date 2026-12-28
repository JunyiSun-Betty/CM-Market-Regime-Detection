"""Step 5: compare persistence, each coin's own LSTM and the pooled LSTM on the test period.

Switches are reported as counts (mean over the 5 seeds), because each coin has only a
handful of them: "caught" are predicted switches to the right regime, "false" are
changes predicted on days without a switch. Two measures use P(switch) instead of the
argmax prediction (see train_lstm.prob_metrics): "top 3n", the true switches among the
3*n days with the highest P(switch), and the Brier score of P(switch) (lower is better;
persistence counts as P(switch) = 0 and has no ranking). "forecaster" is the
known-information forecaster of forecaster.py, where it has been run.

Usage (from the repo root, after evaluate_test.py for every coin and for pooled):
    python paper3_regime_lstm/compare_coins.py                  (chronological split)
    python paper3_regime_lstm/compare_coins.py --set blocks     (random 90-day blocks)
    python paper3_regime_lstm/compare_coins.py --set mech       (chronological, base/regime/mech)
Writes outputs/coin_comparison[_mech].csv/.txt, or outputs/blocks90/coin_comparison_blocks.csv/.txt.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

import config
from train_lstm import metrics

# run list, pooled run, step-4 folder
SETS = {"chrono": (["btc_before", "btc", "btc_common", "eth", "ltc", "xmr"], "pooled", "step4_test"),
        "blocks": (["btc_blocks", "eth_blocks", "ltc_blocks", "xmr_blocks"], "pooled_blocks", "step4_test"),
        "mech": (["btc", "eth", "ltc", "xmr"], "pooled", "step4_test_base_regime_mech")}
NAMES = {"btc_before": "BTC before data fix", "btc_common": "BTC from Dec 2017"}


def summarise(runs: pd.DataFrame, n_switch: int, n_other: int) -> dict:
    """Mean over seeds; rates are turned back into counts."""
    return {
        "macro-F1": runs["test_macro_f1"].mean(),
        "F1 std": runs["test_macro_f1"].std(),
        "caught": (runs["test_switch_recall"] * n_switch).mean(),
        "false": (runs["test_false_switch"] * n_other).mean(),
        "switch F1": runs["test_switch_f1"].mean(),
        "top 3n": runs["test_top3n_switches"].mean() if "test_top3n_switches" in runs else np.nan,
        "Brier": runs["test_brier_switch"].mean() if "test_brier_switch" in runs else np.nan,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", choices=list(SETS), default="chrono")
    args = parser.parse_args()
    runs_list, pooled, step4 = SETS[args.set]
    pooled_dir = config.outputs(pooled) / step4
    by_coin = pd.read_csv(pooled_dir / "test_runs_by_coin.csv")
    rows = []
    for c in runs_list:
        folder = config.outputs(c)
        data = np.load(folder / "lstm_dataset_base.npz")
        y, prev = data["y_test"], data["prev_test"]
        n_switch = int((y != prev).sum())
        info = {"coin": NAMES.get(c, config.label(c)),
                "train switches": int((data["y_train"] != data["prev_train"]).sum()),
                "test switches": n_switch}
        pers = metrics(y, prev, prev)
        rows.append({**info, "model": "persistence", "macro-F1": pers["macro_f1"],
                     "caught": 0, "false": 0, "switch F1": 0.0, "Brier": float(np.mean(y != prev))})
        mech_file = folder / "mechanical_test.json"
        if mech_file.exists():
            m = json.loads(mech_file.read_text())
            t = {f"test_{k}": [v] for k, v in m["test"].items()}
            rows.append({**info, "model": f"forecaster ({m['chosen']})",
                         **summarise(pd.DataFrame(t), n_switch, len(y) - n_switch), "F1 std": np.nan})
        chosen = json.loads((folder / step4 / "selection.json").read_text())
        runs = pd.read_csv(folder / step4 / "test_runs.csv")
        rows.append({**info, "model": f"own ({chosen['features']}, lambda {chosen['lambda']})",
                     **summarise(runs, n_switch, len(y) - n_switch)})
        if c in config.members(pooled):
            chosen = json.loads((pooled_dir / "selection.json").read_text())
            rows.append({**info, "model": f"pooled ({chosen['features']}, lambda {chosen['lambda']})",
                         **summarise(by_coin[by_coin["coin"] == c], n_switch, len(y) - n_switch)})
    table = pd.DataFrame(rows)
    out = config.MODEL / "outputs"
    name = "coin_comparison"
    if args.set == "blocks":
        out, name = out / "blocks90", "coin_comparison_blocks"
    elif args.set == "mech":
        name = "coin_comparison_mech"
    table.round(4).to_csv(out / f"{name}.csv", index=False)
    text = table.round(3).to_string(index=False, na_rep="-")
    (out / f"{name}.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
