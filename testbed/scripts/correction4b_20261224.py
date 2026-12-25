#!/usr/bin/env python3
"""The linear correction of the predictor's decode error, tested again on the evaluation as it stands (2026-12-24): ten model
configurations, 48 placements, after the owner withdrew the Qwen3-14B configuration. Laptop only; nothing runs on the boards.

    python3 testbed/scripts/correction4b_20261224.py register [--dry-run]   # writes testbed/dataset/rule_correction4b_20261224.json
    python3 testbed/scripts/correction4b_20261224.py score                  # writes testbed/results/correction4b_20261224/

The features, the model, the leave-one-family-out test and its bar are correction4_20261024.py's, imported unchanged; only
the table differs (testbed/results/brief_20261023/fe4_pairs.json, re-made that day). It replaces that script's registration
and score, whose table held the withdrawn configuration. The data was already measured, so this repeats a known test on a
smaller table; it is not a new prediction.
"""
import argparse, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import correction4_20261024 as m                            # noqa: E402

m.REG = os.path.join(m.ROOT, "testbed", "dataset", "rule_correction4b_20261224.json")
OUTD = m.OUTD = os.path.join(m.ROOT, "testbed", "results", "correction4b_20261224")


def score(out=None):
    m.OUTD = out or OUTD
    m.score()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("register", "score")); ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    m.register(a.dry_run) if a.cmd == "register" else score()
