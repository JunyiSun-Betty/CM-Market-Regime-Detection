"""Run the whole Paper 3 pipeline for one run (or all), in order, skipping finished steps.

Usage (from the repo root, after data_preprocessing/prepare_coin.py for the coins):
    python paper3_regime_lstm/run.py --coin eth            one run (see config.py / runs.json)
    python paper3_regime_lstm/run.py --coin pooled         runs the four members first
    python paper3_regime_lstm/run.py --all                 every run, then the comparison tables
                                                           (not the team runs)
    python paper3_regime_lstm/run.py --team90 --jobs 7     the 28 team-split runs (team_split.py),
                                                           then export_team90.py and compare_team90.py
Options:
    --jobs N     train N models at the same time (train_lstm.py --jobs)
    --force      redo steps whose output already exists
    --dry-run    only print the commands

Steps (each one is also a script that runs on its own; the output that marks it done):
    0. config.py --make-block-split     block runs only     outputs/blocks90/split.csv
       team_split.py                    team runs only      outputs/team90/split_seed_<seed>.csv
    1. label_regimes.py                 single-coin runs    <prefix>_regimes.csv
    2. build_dataset.py base, regime                        lstm_dataset_<set>.npz
       (base is always built for runs with the forecaster, which reads its targets)
    3. forecaster.py                    if "forecaster"     mechanical_test.json
    4. build_dataset.py mech            if "mech" in sets   lstm_dataset_mech.npz
    5. train_lstm.py, each set                              step3_training_<set>/config.json
    6. evaluate_test.py                                     step4_test/selection.json, and
       (sets without mech, then all sets if mech)           step4_test_base_regime_mech/selection.json
    7. compare_coins.py chrono, blocks, mech   (--all)     outputs/coin_comparison*.txt
What each run uses (sets, forecaster, LIME) is set in runs.json.
"""
from __future__ import annotations

import argparse
import subprocess
import sys

import config

HERE = config.MODEL
DEFAULT_EVAL = ["base", "regime"]          # evaluate_test.py's default --sets
COMPARE = {"chrono": "coin_comparison.txt", "blocks": "blocks90/coin_comparison_blocks.txt",
           "mech": "coin_comparison_mech.txt"}


def steps(run: str, jobs: int) -> list[tuple[str, list[str], object]]:
    """(description, command arguments, output file that marks the step as done)."""
    out, sets = config.outputs(run), config.sets(run)
    s = []
    single = run in config.SINGLE
    if single:
        if config.team_seed(run) is not None:
            s.append(("team split", ["team_split.py"], config.split_file(run)))
        elif config.split_file(run) is not None:
            s.append(("block split", ["config.py", "--make-block-split"], config.split_file(run)))
        s.append(("regime labels", ["label_regimes.py", "--coin", run], out / f"{config.regimes_name(run)}.csv"))
    datasets = [f for f in sets if f != "mech"]
    if single and config.uses_forecaster(run) and "base" not in datasets:
        datasets = ["base", *datasets]        # forecaster.py and evaluate_test.py read its targets
    for fs in datasets:
        s.append((f"dataset {fs}", ["build_dataset.py", "--coin", run, "--features", fs],
                  out / f"lstm_dataset_{fs}.npz"))
    if single and config.uses_forecaster(run):
        s.append(("forecaster", ["forecaster.py", "--coin", run], out / "mechanical_test.json"))
    if "mech" in sets:
        s.append(("dataset mech", ["build_dataset.py", "--coin", run, "--features", "mech"],
                  out / "lstm_dataset_mech.npz"))
    for fs in sets:
        s.append((f"train {fs}", ["train_lstm.py", "--coin", run, "--features", fs, "--jobs", str(jobs)],
                  out / f"step3_training_{fs}" / "config.json"))
    groups = [[f for f in sets if f != "mech"]] + ([sets] if "mech" in sets else [])
    for g in groups:
        folder = "step4_test" if g == DEFAULT_EVAL else "step4_test_" + "_".join(g)
        cmd = ["evaluate_test.py", "--coin", run] + ([] if g == DEFAULT_EVAL else ["--sets", *g])
        cmd += [] if config.lime(run) else ["--no-lime"]
        s.append((f"test {' + '.join(g)}", cmd, out / folder / "selection.json"))
    return s


def execute(run: str, args, done: set) -> None:
    if run in done:
        return
    for m in config.members(run):
        if m != run:
            execute(m, args, done)
    print(f"== {run}")
    for what, cmd, marker in steps(run, args.jobs):
        if marker.exists() and not args.force:
            print(f"   skip  {what:22s} ({marker.relative_to(HERE)} exists)")
            continue
        print(f"   run   {what:22s} python {' '.join(cmd)}")
        if not args.dry_run:
            subprocess.run([sys.executable, str(HERE / cmd[0]), *cmd[1:]], cwd=config.ROOT, check=True)
    done.add(run)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--coin", choices=list(config.COINS))
    what.add_argument("--all", action="store_true")
    what.add_argument("--team90", action="store_true", help="the team-split runs (team_split.py first)")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    done: set = set()
    if args.team90:
        if not config.team_runs():
            raise SystemExit("No team runs yet: run python paper3_regime_lstm/team_split.py first")
        for run in config.team_runs():
            execute(run, args, done)
        for script in ("export_team90.py", "compare_team90.py"):
            print(f"== python {script}")
            if not args.dry_run:
                subprocess.run([sys.executable, str(HERE / script)], cwd=config.ROOT, check=True)
        return
    every = [r for r in config.COINS if config.team_seed(r) is None]
    for run in (every if args.all else [args.coin]):
        execute(run, args, done)
    if args.all:
        print("== comparison tables")
        for name, file in COMPARE.items():
            marker = HERE / "outputs" / file
            if marker.exists() and not args.force:
                print(f"   skip  compare {name:14s} (outputs/{file} exists)")
                continue
            print(f"   run   compare {name:14s} python compare_coins.py --set {name}")
            if not args.dry_run:
                subprocess.run([sys.executable, str(HERE / "compare_coins.py"), "--set", name],
                               cwd=config.ROOT, check=True)


if __name__ == "__main__":
    main()
