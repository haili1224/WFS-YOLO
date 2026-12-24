import torch

from ultralytics.utils.tal import TaskAlignedAssigner as TAL

COMMON_ARGS = {
    "epochs": 300,
    "patience": 100,
    "batch": 8,
    "imgsz": 640,
    "optimizer": "SGD",
    "lr0": 0.01,
    "lrf": 0.01,
    "momentum": 0.937,
    "weight_decay": 0.0005,
    "warmup_epochs": 3.0,
    "warmup_momentum": 0.8,
    "warmup_bias_lr": 0.1,
    "cos_lr": False,
    "nbs": 64,
    "close_mosaic": 10,
    "amp": False,
    "deterministic": True,
    "pretrained": False,
    "workers": 8,
    "cache": False,
    "rect": False,
    "multi_scale": False,
    "fraction": 1.0,
    "single_cls": False,
    "freeze": None,
    "hsv_h": 0.015,
    "hsv_s": 0.7,
    "hsv_v": 0.4,
    "degrees": 0.0,
    "translate": 0.1,
    "scale": 0.5,
    "shear": 0.0,
    "perspective": 0.0,
    "flipud": 0.0,
    "fliplr": 0.5,
    "bgr": 0.0,
    "mosaic": 1.0,
    "mixup": 0.0,
    "copy_paste": 0.0,
    "box": 7.5,
    "cls": 0.5,
    "dfl": 1.5,
    "label_smoothing": 0.0,
    "val": True,
    "split": "val",
    "conf": None,
    "iou": 0.7,
    "max_det": 300,
    "save": True,
    "save_json": False,
}


original = TAL.forward


@torch.no_grad()
def chunked(self, scores, boxes, anchors, labels, gt, mask):
    b, n = scores.shape[0], gt.shape[1]
    chunk = max(1, 1200 // max(1, n))
    if b <= chunk:
        return original(self, scores, boxes, anchors, labels, gt, mask)
    results = []
    for i in range(0, b, chunk):
        sl = slice(i, i + chunk)
        results.append(original(self, scores[sl], boxes[sl], anchors, labels[sl], gt[sl], mask[sl]))
    self.bs = b
    return tuple(torch.cat(t, 0) for t in zip(*results))


ARGS = {
    "split": "val",
    "imgsz": 640,
    "batch": 8,
    "device": "0",
    "workers": 8,
    "conf": 0.001,
    "iou": 0.7,
    "max_det": 300,
    "augment": False,
    "half": False,
    "plots": False,
    "save_json": False,
    "verbose": False,
}
