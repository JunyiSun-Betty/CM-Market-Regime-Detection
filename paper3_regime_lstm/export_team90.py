"""Write Paper 3's output for the combiner: one file per model on the team's 90-day split.

For every team run (team_split.py, 4 coins x 7 seeds), the forecast made on day t for the regime
on day t+1, using only data up to the close of day t:
    outputs/team90/paper3_forecaster_team90.csv   known-information forecaster (forecaster.py)
    outputs/team90/paper3_lstm_team90.csv         regime LSTM, the model chosen on validation
                                                  (evaluate_test.py --sets regime, best-validation seed)

Columns (the team's standard format first, as in Paper 2's file):
    date, coin, seed, set, p_bull, p_bear, p_low_vol, p_high_vol,
    P_Low, P_High, P_Distress, P_Rally, regime_today
The combiner's answer key is tomorrow's regime by Table 2 + Rally: Low = low vol; High, Distress,
Rally = high vol; Rally = bull, Distress = bear (Low and High days are neither). So:
- p_low_vol = P_Low, p_high_vol = P_High + P_Distress + P_Rally (= 1 - P_Low);
- p_bull = P_Rally, p_bear = P_Distress. They do not sum to 1: a day can be neither.
- set = the team's set of day t; only days in the team table are kept (train days included).
- coin = the Crypto Matter id (bitcoin, ethereum, litecoin, monero).
The LSTM file is written only once every team run has its step4_test_regime/ folder.

Usage (from the repo root, after run.py --team90, which also calls this script):
    python paper3_regime_lstm/export_team90.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch

import config
from team_split import OUT, TEAM_FILE
from train_lstm import RegimeLSTM, classes_of, predict_proba

STANDARD = ["date", "coin", "seed", "set", "p_bull", "p_bear", "p_low_vol", "p_high_vol"]
EXTRA = ["P_Low", "P_High", "P_Distress", "P_Rally", "regime_today"]
FOLDER = "step4_test_regime"


def team_sets(seed: int) -> pd.DataFrame:
    team = pd.read_csv(TEAM_FILE, parse_dates=["date"])
    return team[["date", f"seed_{seed}"]].rename(columns={f"seed_{seed}": "set"})


def lstm_model(run: str):
    """The chosen regime LSTM of a run and its dataset, or None if it is not trained yet."""
    folder = config.outputs(run) / FOLDER
    if not (folder / "selection.json").exists():
        return None
    sel = json.loads((folder / "selection.json").read_text())
    data = dict(np.load(config.outputs(run) / f"lstm_dataset_{sel['features']}.npz"))
    model = RegimeLSTM(data["X_train"].shape[2], len(classes_of(data)))
    path = folder / f"lstm_{sel['features']}_lambda_{sel['lambda']}_seed_{sel['best_seed']}.pt"
    model.load_state_dict(torch.load(path))
    return model, data


def forecaster_probs(run: str, classes: list[str]) -> pd.DataFrame:
    mech = pd.read_csv(config.outputs(run) / f"mechanical_{config.prefix(run)}.csv", parse_dates=["date"])
    return mech[["date", *[f"P_{c}" for c in classes]]]


def lstm_probs(run: str, classes: list[str]) -> pd.DataFrame | None:
    found = lstm_model(run)
    if found is None:
        return None
    model, data = found
    frames = []
    for s in ("train", "validation", "test"):
        p = predict_proba(model, torch.tensor(data[f"X_{s}"]))
        # a sample whose target is day t+1 is the forecast made on day t
        dates = pd.to_datetime(data[f"date_{s}"]) - pd.Timedelta(days=1)
        frames.append(pd.DataFrame({"date": dates, **{f"P_{c}": p[:, g] for g, c in enumerate(classes)}}))
    return pd.concat(frames).sort_values("date")


def standard(run: str, probs: pd.DataFrame) -> pd.DataFrame:
    """Standard columns for one run: team days only, with the team's set of day t."""
    seed, coin, classes = config.team_seed(run), config.COINS[run]["coin"], config.classes(run)
    lab = pd.read_csv(config.outputs(run) / f"{config.regimes_name(run)}.csv", parse_dates=["date"])
    df = team_sets(seed).merge(probs, on="date", how="inner")
    df = df.merge(lab[["date", "regime", "split"]], on="date", how="left")
    # validation and test days carry the team's set in the labels, so nothing was fitted on them
    held = df["set"].isin(["validation", "test"])
    if not (df.loc[held, "set"] == df.loc[held, "split"]).all():
        raise AssertionError(f"{run}: validation/test days differ from the team table")
    if df[[f"P_{c}" for c in classes]].isna().any().any():
        raise ValueError(f"{run}: missing probabilities")
    if "P_Rally" not in df:                    # runs without the Rally regime
        df["P_Rally"] = 0.0
    # = P_High + P_Distress + P_Rally, written as 1 - P_Low so that rounding in the forecaster's
    # file (5 decimals) cannot push it above 1
    df["p_low_vol"] = df["P_Low"]
    df["p_high_vol"] = 1 - df["P_Low"]
    df["p_bull"] = df["P_Rally"]
    df["p_bear"] = df["P_Distress"]
    df["coin"] = config.DATA[coin]["cm_id"]
    df["seed"] = seed
    df["regime_today"] = df["regime"]
    return df[STANDARD + EXTRA]


def check(df: pd.DataFrame, name: str) -> None:
    """The contract of the team's standard file."""
    runs = df.groupby(["coin", "seed"]).size()
    if len(runs) != 4 * 7:
        raise AssertionError(f"{name}: {len(runs)} coin-seed pairs instead of 28")
    if df.duplicated(["date", "coin", "seed"]).any():
        raise AssertionError(f"{name}: duplicate (date, coin, seed)")
    probs = df[["p_bull", "p_bear", "p_low_vol", "p_high_vol", "P_Low", "P_High", "P_Distress", "P_Rally"]]
    if not ((probs >= -1e-9) & (probs <= 1 + 1e-9)).all().all():
        raise AssertionError(f"{name}: probabilities outside [0, 1]")
    if not np.allclose(df["p_low_vol"] + df["p_high_vol"], 1, atol=1e-6):
        raise AssertionError(f"{name}: p_low_vol + p_high_vol != 1")
    if not np.allclose(df[["P_Low", "P_High", "P_Distress", "P_Rally"]].sum(axis=1), 1, atol=1e-4):
        raise AssertionError(f"{name}: regime probabilities do not sum to 1")
    for seed, g in df.groupby("seed"):
        team = team_sets(seed).set_index("date")["set"]
        if not (g.set_index("date")["set"] == team.reindex(g["date"])).all():
            raise AssertionError(f"{name}: set differs from the team table for seed {seed}")


def write(frames: list[pd.DataFrame], name: str) -> None:
    df = pd.concat(frames).sort_values(["coin", "seed", "date"]).reset_index(drop=True)
    check(df, name)
    df.to_csv(OUT / name, index=False, date_format="%Y-%m-%d", float_format="%.5f")
    days = df.groupby(["coin", "set"]).size().unstack() // 7
    print(f"{name}: {len(df)} rows; days per coin and set (one seed):")
    print(days.to_string())


def main() -> None:
    runs = config.team_runs()
    if not runs:
        raise SystemExit("No team runs: run python paper3_regime_lstm/team_split.py first")
    write([standard(r, forecaster_probs(r, config.classes(r))) for r in runs], "paper3_forecaster_team90.csv")
    lstm = {r: lstm_probs(r, config.classes(r)) for r in runs}
    missing = [r for r, p in lstm.items() if p is None]
    if missing:
        print(f"LSTM file not written: {len(missing)} runs have no {FOLDER}/ yet, e.g. {missing[0]}")
        return
    write([standard(r, p) for r, p in lstm.items()], "paper3_lstm_team90.csv")


if __name__ == "__main__":
    main()
