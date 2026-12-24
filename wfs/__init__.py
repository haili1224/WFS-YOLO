"""Build the paper's four-scale detectors with Ultralytics 8.2.29."""

import sys
from pathlib import Path
from types import ModuleType

import ultralytics
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn import tasks

from . import ablation, attention, common_utils_mbyolo, fsfe, mamba_yolo, superwave_mamba, watt
from .protocol import TAL as TAL
from .protocol import chunked as chunked

if ultralytics.__version__ != "8.2.29":
    raise RuntimeError("Install the pinned Ultralytics version from requirements.txt")

ROOT = Path(__file__).resolve().parents[1]
MODELS = {p.stem: p for p in (ROOT / "models").glob("*.yaml")}
for name in ("se", "eca", "no_ssm", "hf_only", "spatial"):
    MODELS[name] = MODELS["wfs"]

# Preserve import paths used by earlier WFS checkpoints.
for module in (common_utils_mbyolo, mamba_yolo, superwave_mamba, fsfe, watt):
    sys.modules.setdefault("ultralytics.nn.modules." + module.__name__.split(".")[-1], module)
for package in ("experiments", "experiments.fsfe_attention", "experiments.wd_xss_ablation"):
    sys.modules.setdefault(package, ModuleType(package))
sys.modules.setdefault("experiments.fsfe_attention.modules", attention)
sys.modules.setdefault("experiments.wd_xss_ablation.modules", ablation)
sys.modules.setdefault("experiments.spatial_control", attention)

# Each custom layer preserves width. Supply its scaled channel arguments
# explicitly so upstream parse_model can treat it as a shape-preserving layer.
custom = (superwave_mamba.SuperletWaveXSSBlock, watt.WAttBlock, fsfe.FSFE)
for module in custom:
    setattr(tasks, module.__name__, module)
upstream_parse = tasks.parse_model


def parse_model(d, ch, verbose=True):
    for layer in d["backbone"]:
        if layer[2] in {m.__name__ for m in custom}:
            if layer[0] != -1:
                raise ValueError("Custom layers must consume the previous feature map")
            channels = tasks.make_divisible(layer[3][0] * d["width_multiple"], 8)
            layer[3] = [channels, channels, *layer[3][1:]]
    return upstream_parse(d, ch, verbose)


tasks.parse_model = parse_model


def configure(model, variant):
    if (
        variant != "f16"
        and model.yaml["nc"] == 10
        and any(isinstance(m, fsfe.FSFE) for m in model.model)
    ):
        attention.restore_paper_fsfe(model)
    if variant in ("se", "eca"):
        attention.replace_fsfe(model, variant)
    if variant in ("no_ssm", "hf_only"):
        ablation.replace_wd_xss(model, variant)
    if variant == "spatial":
        model.model[11].__class__ = attention.SpatialMagnitude
    return model


def build(variant="wfs", nc=10):
    return configure(tasks.DetectionModel(str(MODELS[variant]), nc=nc, verbose=False), variant)


class Trainer(DetectionTrainer):
    variant = "wfs"

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = configure(super().get_model(cfg, None, False), self.variant)
        if weights is not None:
            model.load(weights)
        return model
