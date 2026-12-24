import argparse
import hashlib
import json
import platform
import statistics
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import wfs  # noqa: F401 - register the paper modules
from thop import profile

from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.utils.ops import non_max_suppression
from ultralytics.utils.torch_utils import get_flops


def summary(vals):
    a = np.asarray(vals, dtype=np.float64)
    mean = float(a.mean())
    return {
        "mean_ms": mean,
        "median_ms": float(np.median(a)),
        "p90_ms": float(np.percentile(a, 90)),
        "p95_ms": float(np.percentile(a, 95)),
        "std_ms": float(a.std(ddof=1)),
        "fps_1000_over_mean": 1000.0 / mean,
    }


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, choices=[640, 1024], required=True)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--output", required=True)
    opt = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    image_paths = sorted(opt.images.glob("*.jpg"))
    if len(image_paths) < 10:
        raise RuntimeError("VisDrone validation images unavailable")
    sample_paths = [image_paths[i * (len(image_paths) - 1) // 9] for i in range(10)]
    letterbox = LetterBox(new_shape=(opt.imgsz, opt.imgsz), auto=False, stride=32)
    cpu_inputs = []
    for path in sample_paths:
        bgr = cv2.imread(str(path))
        if bgr is None:
            raise RuntimeError(f"Cannot read {path}")
        bgr = letterbox(image=bgr)
        rgb_chw = np.ascontiguousarray(bgr[:, :, ::-1].transpose(2, 0, 1))
        cpu_inputs.append(torch.from_numpy(rgb_chw).unsqueeze(0).float().div_(255))

    weight_path = opt.weights
    if not weight_path.is_file():
        raise FileNotFoundError(weight_path)
    model = YOLO(str(weight_path)).model.float().cuda().eval()
    before = sum(p.numel() for p in model.parameters())
    model.fuse(verbose=False)
    model.eval()
    after = sum(p.numel() for p in model.parameters())
    nc = len(model.names)

    with torch.inference_mode():
        for i in range(opt.warmup):
            x = cpu_inputs[i % len(cpu_inputs)].cuda()
            out = model(x)
            pred = out[0] if isinstance(out, (tuple, list)) else out
            boxes = non_max_suppression(pred, conf_thres=0.25, iou_thres=0.70, max_det=300, nc=nc)
        torch.cuda.synchronize()
        del x, out, pred, boxes
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        forward, total, box_counts = [], [], []
        for i in range(opt.iterations):
            x = cpu_inputs[i % len(cpu_inputs)].cuda()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = model(x)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            pred = out[0] if isinstance(out, (tuple, list)) else out
            boxes = non_max_suppression(pred, conf_thres=0.25, iou_thres=0.70, max_det=300, nc=nc)
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            forward.append((t1 - t0) * 1000)
            total.append((t2 - t0) * 1000)
            box_counts.append(len(boxes[0]))
            del x, out, pred, boxes
        peak_alloc = torch.cuda.max_memory_allocated()
        peak_reserved = torch.cuda.max_memory_reserved()
        x = cpu_inputs[0].cuda()
        torch.cuda.synchronize()
        direct_macs, _ = profile(model, inputs=(x,), verbose=False)
        repo_estimate = get_flops(model, opt.imgsz)

    result = {
        "model": weight_path.stem,
        "weights": str(weight_path),
        "weights_sha256": sha256(weight_path),
        "imgsz": opt.imgsz,
        "classes": nc,
        "batch": 1,
        "dtype": "float32",
        "fused": True,
        "warmup": opt.warmup,
        "iterations": opt.iterations,
        "samples": [p.name for p in sample_paths],
        "thresholds": {"conf": 0.25, "iou": 0.70, "max_det": 300},
        "timing": "synchronized wall time; input already on GPU; forward includes network decoding; second timing adds NMS; no disk, resize, transfer or output rendering",
        "forward_ms": forward, "total_ms": total, "detections": box_counts,
        "forward": summary(forward),
        "forward_plus_nms": summary(total),
        "detections_per_image_mean": statistics.mean(box_counts),
        "peak_allocated_MiB": peak_alloc / 2**20,
        "peak_reserved_MiB": peak_reserved / 2**20,
        "memory_scope": "process PyTorch CUDA allocated/reserved peak including fused model, one input and forward+NMS tensors; excludes CUDA context, other processes and non-PyTorch allocations",
        "parameters_unfused": before,
        "parameters_fused": after,
        "thop_actual_input_macs": direct_macs,
        "thop_actual_input_gflops_2_per_mac": direct_macs * 2 / 1e9,
        "repo_get_flops_gflops": repo_estimate,
        "flops_scope": "THOP default rules, known exclusions include FFT/IFFT, functional wavelet ops and CUDA selective scan; not total complete model FLOPs",
        "cuda_gpu": torch.cuda.get_device_name(0),
        "cuda_total_MiB": torch.cuda.get_device_properties(0).total_memory / 2**20,
        "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "python": platform.python_version(),
        "opencv": cv2.__version__,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "tf32_cudnn": torch.backends.cudnn.allow_tf32,
    }
    path = Path(opt.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
