"""Convert one existing split to YOLO labels. Images are linked locally."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import yaml
from PIL import Image

VIS = [
    "pedestrian",
    "people",
    "bicycle",
    "car",
    "van",
    "truck",
    "tricycle",
    "awning-tricycle",
    "bus",
    "motor",
]
DOTA = [
    "plane",
    "baseball-diamond",
    "bridge",
    "ground-track-field",
    "small-vehicle",
    "large-vehicle",
    "ship",
    "tennis-court",
    "basketball-court",
    "storage-tank",
    "soccer-ball-field",
    "roundabout",
    "harbor",
    "swimming-pool",
    "helicopter",
]


def boxes(kind, path, names):
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if kind == "visdrone":
            if not line.strip():
                continue
            x, y, w, h, score, category, *_ = map(int, line.strip().rstrip(",").split(","))
            if score and 1 <= category <= 10:
                yield category - 1, (x, y, w, h)
        else:
            fields = line.split()
            if len(fields) < 9:
                continue
            x, y = list(map(float, fields[:8:2])), list(map(float, fields[1:8:2]))
            yield names.index(fields[8]), (min(x), min(y), max(x) - min(x), max(y) - min(y))


def encode(label, width, height):
    category, (x, y, w, h) = label
    left, right = max(0, x), min(width, x + w)
    top, bottom = max(0, y), min(height, y + h)
    if left >= right or top >= bottom:
        return ""
    xywh = [
        (left + right) / (2 * width),
        (top + bottom) / (2 * height),
        (right - left) / width,
        (bottom - top) / height,
    ]
    return str(category) + " " + " ".join(f"{v:.12g}" for v in xywh) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=["visdrone", "dota", "aitod"])
    p.add_argument("split", choices=["train", "val"])
    for key in ("images", "annotations", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    a = p.parse_args()
    names = VIS if a.dataset == "visdrone" else DOTA
    if a.dataset == "aitod":
        data = json.loads(a.annotations.read_text())
        groups = defaultdict(list)
        names_by_id = {item["id"]: item["name"] for item in data["categories"]}
        names = [names_by_id[k] for k in sorted(names_by_id)]
        if len(names) != 8:
            raise ValueError("Expected the eight classes of original AI-TOD")
        for ann in data["annotations"]:
            if not ann.get("iscrowd") and not ann.get("ignore"):
                category = names.index(names_by_id[ann["category_id"]])
                groups[ann["image_id"]].append((category, ann["bbox"]))
        records = [(a.images / item["file_name"], groups[item["id"]]) for item in data["images"]]
    else:
        records = [
            (f, boxes(a.dataset, a.annotations / (f.stem + ".txt"), names))
            for f in sorted(a.images.iterdir())
            if f.suffix.lower() in {".jpg", ".png", ".jpeg", ".tif"}
        ]
    if not records or len({f.stem for f, _ in records}) != len(records):
        raise ValueError("Expected a nonempty split with unique image stems")
    config = {
        "path": str(a.output.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": names,
    }
    dest = a.output / "data.yaml"
    if dest.exists() and yaml.safe_load(dest.read_text()) != config:
        raise ValueError("Output dataset differs from this split")
    images = a.output / "images" / a.split
    labels = a.output / "labels" / a.split
    images.mkdir(parents=True, exist_ok=False)
    labels.mkdir(parents=True, exist_ok=False)
    count = 0
    for image, items in records:
        with Image.open(image) as img:
            text = "".join(encode(item, *img.size) for item in items)
        (images / image.name).symlink_to(image.resolve())
        (labels / (image.stem + ".txt")).write_text(text)
        count += text.count("\n")
    dest.write_text(yaml.safe_dump(config, sort_keys=False))
    print(dest, len(records), "images,", count, "labels")


if __name__ == "__main__":
    main()
