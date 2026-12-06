"""Summarise patient-level k-fold CV runs (LUS-020+): mean +- std over folds of val/test macro Dice and per-class test Dice.

Fetches metrics.json of every outputs/v2_cv_<config>_f<k>_<job>/stage1/ run from PERUN to outputs/perun/ (rsync from the
Mac, read-only on the server) and prints one table per config. Run on the Mac:
    python3 scripts/cv_summary.py [--no_fetch]
"""

import argparse
import glob
import json
import os
import re
import statistics
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOCAL = os.path.join(ROOT, "outputs", "perun")
REMOTE = "tuke-hpc:/mnt/home/dmshke874/dp/zs_2026/outputs/"


def fetch():
    subprocess.run(["rsync", "-a", "--prune-empty-dirs", "--include=v2_cv_*/", "--include=v2_cv_*/stage1/",
                    "--include=metrics.json", "--exclude=*", REMOTE, LOCAL + "/"], check=True)


def fmt(xs):
    if not xs:
        return "      -      "
    sd = statistics.stdev(xs) if len(xs) > 1 else 0.0
    return f"{statistics.mean(xs):.3f} ± {sd:.3f}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--no_fetch", action="store_true")
    args = p.parse_args()
    if not args.no_fetch:
        fetch()
    runs = {}
    for path in sorted(glob.glob(os.path.join(LOCAL, "v2_cv_*", "stage1", "metrics.json"))):
        m = re.match(r"v2_cv_(.+)_f(\d+)_(\d+)$", os.path.basename(os.path.dirname(os.path.dirname(path))))
        if m:
            runs.setdefault(m.group(1), {})[int(m.group(2))] = json.load(open(path))
    for cfg, folds in runs.items():
        ms = [folds[k] for k in sorted(folds)]
        print(f"\n== {cfg}: folds {sorted(folds)} ({len(folds)} done)")
        print(f"  val  macro Dice  {fmt([m['val']['macro']['dice_global'] for m in ms])}")
        print(f"  test macro Dice  {fmt([m['test']['macro']['dice_global'] for m in ms])}")
        print(f"  test per-frame   {fmt([m['test']['macro']['dice_per_frame'] for m in ms])}")
        print(f"  best epochs      {[m['best_epoch'] for m in ms]}")
        for c in ms[0]["test"]["per_class"]:
            xs = [m["test"]["per_class"][c]["dice_global"] for m in ms if m["test"]["per_class"][c]["dice_global"] is not None]
            print(f"    {c:20s} {fmt(xs)}   per fold {[round(x, 3) for x in xs]}")


if __name__ == "__main__":
    main()
