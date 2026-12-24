import argparse
import json
import random
from pathlib import Path

import torch
from wfs.fsfe import FSFE
from wfs.protocol import ARGS

from ultralytics import YOLO
from ultralytics.models.yolo.detect.val import DetectionValidator

res = {}


def save():
    (out / "checks.json").write_text(json.dumps(res, indent=2))


orig = FSFE.forward


def direct(self, x):
    x = self.proj(x)
    spatial = self.spatial(x)
    if mode == "spectral":
        z = torch.fft.fft2(x, norm="ortho")
        mag = (z.real**2 + z.imag**2 + 1e-6).sqrt()
    else:
        mag = (x**2 + 1e-6).sqrt()
    y = x * (1 + self.freq_channel_attn(mag))
    return x + self.fuse(torch.cat([spatial, y * self.spatial_gate(x)], 1))


class Val(DetectionValidator):
    def get_stats(self):
        vals = []
        for n, c, t in zip(self.stats["target_cls"], self.stats["conf"], self.stats["tp"]):
            keep = c >= 0.25
            vals.append([len(n), int(keep.sum()), int(t[keep, 0].sum())])
        res[mode]["gt_det_tp"] = vals
        return super().get_stats()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tables 6 and 7 and per-image counts for Fig 5")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    opt = parser.parse_args()
    if not opt.weights.is_file() or not opt.data.is_file():
        raise FileNotFoundError("Supply existing local files")
    if not torch.cuda.is_available():
        parser.error("CUDA is required for block timings")
    out = opt.output
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(0)
    m = YOLO(str(opt.weights)).model.float().eval()
    with torch.no_grad():
        probes = torch.tensor([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1.0]]).reshape(
            4, 1, 2, 2
        )
        for k, v in m.named_modules():
            if type(v).__name__ == "SuperletDWT":
                res[k] = (v(probes) - v(probes * 0)).flatten(1).T.abs().tolist()
        save()
        f = m.model[11].cuda()
        x = torch.randn(1, 512, 20, 20, device="cuda")
        modes = {"original": orig, "spectral": direct, "spatial": direct}
        for mode, fn in modes.items():
            FSFE.forward = fn
            y = f(x)
            if mode == "original":
                ref = y
            res[mode] = {"max_diff": (ref - y).abs().max().item(), "ms": []}
            for _ in range(50):
                f(x)
        for _ in range(11):
            keys = list(modes)
            random.Random(_).shuffle(keys)
            for mode in keys:
                FSFE.forward = modes[mode]
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                for j in range(100):
                    f(x)
                b.record()
                b.synchronize()
                res[mode]["ms"].append(a.elapsed_time(b) / 100)
        save()
    for mode, fn in modes.items():
        FSFE.forward = fn
        y = YOLO(str(opt.weights))
        args = dict(ARGS, batch=8, workers=2)
        metrics = y.val(
            validator=Val, data=str(opt.data.resolve()), project=str(out.resolve()), name=mode, **args
        )
        res[mode]["metrics"] = metrics.results_dict
        save()
