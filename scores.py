"""Select both mAP values at one epoch, and optionally pair runs by seed."""

import argparse
import csv
import statistics
from pathlib import Path


def best(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = [
            (int(r["epoch"]), 100 * float(r["metrics/mAP50(B)"]), 100 * float(r["metrics/mAP50-95(B)"]))
            for r in csv.DictReader(f, skipinitialspace=True)
        ]
    return max(rows, key=lambda r: 0.1 * r[1] + 0.9 * r[2])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("logs", type=Path, nargs="+")
    p.add_argument("--reference", type=Path, nargs="+", help="Baseline logs in identical seed order")
    a = p.parse_args()
    if a.reference and len(a.reference) != len(a.logs):
        p.error("Supply exactly one reference per run")
    values = []
    for i, path in enumerate(a.logs):
        e, x, y = best(path)
        print(path, e, f"{x:.3f}", f"{y:.3f}")
        if a.reference:
            e0, u, v = best(a.reference[i])
            print("Reference", a.reference[i], e0, f"{u:.3f}", f"{v:.3f}")
            values.append((x - u, y - v))
        else:
            values.append((x, y))
    if len(values) > 1:
        for metric, column in zip(["AP50", "AP50-95"], zip(*values)):
            print(
                metric,
                "paired change" if a.reference else "score",
                f"{statistics.mean(column):.3f} ± {statistics.stdev(column):.3f}",
            )
