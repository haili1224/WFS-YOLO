"""Train, validate, predict or profile the paper models."""

import argparse
from pathlib import Path

import torch
import yaml
from thop import profile
from wfs import MODELS, TAL, Trainer, build, chunked, common_utils_mbyolo
from wfs.protocol import ARGS, COMMON_ARGS

from ultralytics import YOLO

# Number of categories, image side and batch size.
SETS = {"visdrone": (10, 640, 8), "aitod": (8, 640, 4), "dota": (15, 1024, 2)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["train", "val", "predict", "profile"])
    parser.add_argument("--model", choices=sorted(MODELS), default="wfs")
    parser.add_argument("--dataset", choices=SETS, default="visdrone")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--weights", type=Path, help="Trusted local .pt file")
    parser.add_argument("--source", help="Image or directory for prediction")
    parser.add_argument("--device", default="0")
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--imgsz", type=int)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--project", type=Path, default=Path("runs"))
    parser.add_argument(
        "--labels", action="store_true", help="Write normalized predictions with confidence"
    )
    a = parser.parse_args()
    nc, size, batch = SETS[a.dataset]
    size, batch = a.imgsz or size, a.batch or batch
    if a.dataset != "visdrone" and a.model not in ("wfs", "p2"):
        parser.error("Module controls use VisDrone.")
    if a.action in ("train", "val"):
        if not a.data or not a.data.is_file():
            parser.error("--data must point to a local detection YAML")
        info = yaml.safe_load(a.data.read_text())
        if len(info["names"]) != nc:
            parser.error(f"Expected {nc} classes for {a.dataset}")
    if a.weights and not a.weights.is_file():
        parser.error("Checkpoint does not exist")
    if a.action in ("val", "predict") and not a.weights:
        parser.error("Supply --weights")
    if (
        a.device != "cpu"
        and common_utils_mbyolo.selective_scan_cuda_core is None
        and a.model not in ("p2", "v5s")
    ):
        parser.error("Build the CUDA extension first or use --device cpu")
    if a.action == "profile":
        if a.weights:
            parser.error(
                "Profiling uses architecture definitions. Use benchmark.py for trained weights."
            )
        model = build(a.model, nc).eval().to("cpu" if a.device == "cpu" else "cuda:" + a.device)
        k = len(model.yaml["backbone"])
        count = lambda m: sum(p.numel() for p in m.parameters())
        print(
            "backbone",
            count(model.model[:k]),
            "neck",
            count(model.model[k:-1]),
            "head",
            count(model.model[-1]),
            "total",
            count(model),
        )
        model.fuse(verbose=False)
        with torch.no_grad():
            x = next(model.parameters()).new_zeros(1, 3, size, size)
            macs = profile(model, inputs=(x,), verbose=False)[0]
            print(f"{size} x {size}: {2 * macs / 1e9:.2f} GFLOPs")
        return
    out = {"project": str(a.project.resolve()), "name": f"{a.dataset}_{a.model}_{a.seed}_{a.action}"}
    if a.action == "train":
        opts = dict(
            COMMON_ARGS,
            **out,
            model=str(MODELS[a.model]),
            data=str(a.data.resolve()),
            seed=a.seed,
            epochs=a.epochs,
            device=a.device,
            workers=a.workers,
            imgsz=size,
            batch=batch,
            plots=False,
        )
        if a.epochs <= 10:
            opts["close_mosaic"] = 0
        if a.dataset != "visdrone" or a.model == "p2":
            opts["amp"] = a.device != "cpu"
        if a.model == "p2":
            opts["optimizer"] = "auto"
        if a.weights:
            opts["pretrained"] = str(a.weights.resolve())
        TAL.forward = chunked
        trainer = Trainer(overrides=opts)
        trainer.variant = a.model
        trainer.train()
        return
    detector = YOLO(str(a.weights.resolve()), task="detect")
    if len(detector.names) != nc:
        parser.error("Checkpoint class count does not match the dataset.")
    if a.action == "val":
        opts = dict(
            ARGS,
            **out,
            device=a.device,
            imgsz=size,
            workers=a.workers,
            batch=batch,
            save_txt=a.labels,
            save_conf=a.labels,
        )
        print(detector.val(data=str(a.data.resolve()), **opts).results_dict)
    else:
        if not a.source:
            parser.error("Supply --source for prediction")
        detector.predict(
            source=a.source,
            device=a.device,
            imgsz=size,
            save=True,
            save_txt=a.labels,
            save_conf=a.labels,
            **out,
        )


if __name__ == "__main__":
    main()
