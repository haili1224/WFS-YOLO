import argparse
import csv
import json
import statistics
from pathlib import Path

parser = argparse.ArgumentParser(description="Summarize the VisDrone control experiment")
parser.add_argument("root", type=Path)
root = parser.parse_args().root
data = json.loads((root / "checks.json").read_text())
with (root / "validation_summary.csv").open("w") as f:
    w = csv.writer(f)
    w.writerow(
        [
            "mode",
            "mAP50_pct",
            "mAP50_95_pct",
            "median_ms",
            "min_labels",
            "max_labels",
            "images",
            "labels",
            "TP",
            "FP",
            "FP_per_image",
            "recall_pct",
        ]
    )
    for k in ["original", "spectral", "spatial"]:
        d = data[k]
        m = d["metrics"]
        assert len(d["gt_det_tp"]) == 548 and sum(x[0] for x in d["gt_det_tp"]) == 38759
        for lo, hi in [(0, 50), (50, 100), (100, float("inf"))]:
            a = [x for x in d["gt_det_tp"] if lo <= x[0] < hi]
            g, p, t = map(sum, zip(*a))
            w.writerow(
                [
                    k,
                    100 * m["metrics/mAP50(B)"],
                    100 * m["metrics/mAP50-95(B)"],
                    statistics.median(d["ms"]),
                    lo,
                    hi - 1,
                    len(a),
                    g,
                    t,
                    p - t,
                    (p - t) / len(a),
                    100 * t / g,
                ]
            )
