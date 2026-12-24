"""Scale evaluation in Table 4, using the original 640-square coordinate convention."""

import argparse
import json
from pathlib import Path

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

IMG_W = 640
IMG_H = 640

# VisDrone 类别 (10类, index 0~9)
VISDRONE_CATEGORIES = [
    {"id": 0, "name": "pedestrian"},
    {"id": 1, "name": "people"},
    {"id": 2, "name": "bicycle"},
    {"id": 3, "name": "car"},
    {"id": 4, "name": "van"},
    {"id": 5, "name": "truck"},
    {"id": 6, "name": "tricycle"},
    {"id": 7, "name": "awning-tricycle"},
    {"id": 8, "name": "bus"},
    {"id": 9, "name": "motor"},
]


def yolo_to_coco_bbox(x, y, w, h, img_w=640, img_h=640):
    """YOLO归一化坐标 (x_center, y_center, w, h) → COCO [x, y, w, h] (像素)"""
    abs_x = (x - w / 2) * img_w
    abs_y = (y - h / 2) * img_h
    abs_w = w * img_w
    abs_h = h * img_h
    return [float(abs_x), float(abs_y), float(abs_w), float(abs_h)]


def load_yolo_labels(txt_path, has_conf=False):
    """读取YOLO格式标签"""
    boxes = []
    if not txt_path.exists():
        return boxes
    with open(txt_path, "r") as f:
        for line in f:
            p = line.strip().split()
            if len(p) < 5:
                continue
            cls = int(float(p[0]))
            x, y, w, h = map(float, p[1:5])
            conf = float(p[5]) if has_conf and len(p) >= 6 else 1.0
            boxes.append({"cls": cls, "bbox": [x, y, w, h], "conf": conf})
    return boxes


def build_gt_coco(label_dir, img_dir):
    """将GT YOLO标签 → COCO annotations JSON"""
    img_dir = Path(img_dir)
    label_dir = Path(label_dir)

    images = []
    annotations = []
    ann_id = 1

    img_files = sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png"))
    print(f"  构建GT: {len(img_files)} 张图片...")

    for img_id, img_path in enumerate(img_files, start=1):
        # 图片信息
        images.append(
            {
                "id": img_id,
                "file_name": img_path.name,
                "width": IMG_W,
                "height": IMG_H,
            }
        )

        # 对应标签
        label_path = label_dir / f"{img_path.stem}.txt"
        gts = load_yolo_labels(label_path, has_conf=False)

        for gt in gts:
            bbox = yolo_to_coco_bbox(*gt["bbox"], IMG_W, IMG_H)
            area = bbox[2] * bbox[3]

            annotations.append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": gt["cls"],
                    "bbox": bbox,
                    "area": area,
                    "iscrowd": 0,
                    "segmentation": [],
                }
            )
            ann_id += 1

    coco_gt = {
        "images": images,
        "annotations": annotations,
        "categories": VISDRONE_CATEGORIES,
    }

    print(f"  GT: {len(images)} 张图, {len(annotations)} 个标注")
    return coco_gt


def build_pred_coco(label_dir, img_id_map, has_conf=True):
    """将预测YOLO标签 → COCO results JSON"""
    label_dir = Path(label_dir)
    results = []

    print(f"  构建预测: {label_dir}")

    for img_name, img_id in img_id_map.items():
        label_path = label_dir / f"{Path(img_name).stem}.txt"
        preds = load_yolo_labels(label_path, has_conf=has_conf)

        for pred in preds:
            bbox = yolo_to_coco_bbox(*pred["bbox"], IMG_W, IMG_H)

            results.append(
                {
                    "image_id": img_id,
                    "category_id": pred["cls"],
                    "bbox": bbox,
                    "score": pred["conf"],
                }
            )

    print(f"  预测: {len(results)} 个检测框")
    return results


def evaluate_coco(gt_json, pred_json, model_name):
    """用pycocotools计算AP (AP@0.5 和 AP@0.5:0.95)"""
    coco_gt = COCO()
    coco_gt.dataset = dict(gt_json, info={})
    coco_gt.createIndex()
    if not pred_json:
        raise ValueError("No predicted boxes found")
    coco_dt = coco_gt.loadRes(pred_json)
    coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    # coco_eval.eval['precision'] 形状: (T=10, R=101, K=10, A=4, M=3)
    #   T: IoU阈值 [0.5, 0.55, ..., 0.95], T=0 -> IoU=0.50
    #   R: recall 点 (101个)
    #   K: 类别 (10类)
    #   A: 面积 [all, small, medium, large]
    #   M: maxDets [1, 10, 100]
    p = coco_eval.eval["precision"]

    # ----- AP@0.5:0.95 (10个IoU平均) -----
    ap_all_95 = p[:, :, :, 0, 2].mean() * 100  # area=all, maxDets=100
    ap_s_95 = p[:, :, :, 1, 2].mean() * 100  # area=small
    ap_m_95 = p[:, :, :, 2, 2].mean() * 100  # area=medium
    ap_l_95 = p[:, :, :, 3, 2].mean() * 100  # area=large

    # ----- AP@0.5 (只用IoU=0.50) -----
    ap_all_50 = p[0, :, :, 0, 2].mean() * 100
    ap_s_50 = p[0, :, :, 1, 2].mean() * 100
    ap_m_50 = p[0, :, :, 2, 2].mean() * 100
    ap_l_50 = p[0, :, :, 3, 2].mean() * 100

    return {
        # AP@0.5:0.95
        "AP": ap_all_95,
        "AP_S": ap_s_95,
        "AP_M": ap_m_95,
        "AP_L": ap_l_95,
        # AP@0.5
        "AP50": ap_all_50,
        "AP50_S": ap_s_50,
        "AP50_M": ap_m_50,
        "AP50_L": ap_l_50,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--pred", type=Path, required=True)
    args = parser.parse_args()
    gt = build_gt_coco(args.labels, args.images)
    if not gt["annotations"]:
        raise ValueError("No ground truth found")
    mapping = {item["file_name"]: item["id"] for item in gt["images"]}
    pred = build_pred_coco(args.pred, mapping)
    print(json.dumps(evaluate_coco(gt, pred, "detector"), indent=2))
