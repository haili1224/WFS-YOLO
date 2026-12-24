"""Summarize user-supplied validation scores by model."""
import argparse
import csv
from decimal import Decimal, ROUND_HALF_UP
from statistics import mean, stdev


def summarize(path):
    models = {}
    with open(path, encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream, skipinitialspace=True):
            seeds = models.setdefault(row["model"], {})
            seed = int(row["seed"])
            if seed in seeds:
                raise ValueError("Duplicate model and seed")
            seeds[seed] = [Decimal(row[k]) for k in ("AP50_pct", "AP50_95_pct")]
    for model, seeds in models.items():
        if set(seeds) != {0, 1}:
            raise ValueError(f"{model} requires seeds 0 and 1")
        for name, values in zip(("AP50", "AP50-95"), zip(*seeds.values())):
            stats = [v.quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)
                     for v in (mean(values), stdev(values))]
            print(model, name, stats[0], "+/-", stats[1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores")
    summarize(parser.parse_args().scores)
