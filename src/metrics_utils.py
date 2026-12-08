"""Shared COCO mAP50-95, per-class AP, NMS postprocessing, and F1 operating-point utilities."""

from __future__ import annotations

import io
from contextlib import redirect_stdout
from typing import Any

import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torchvision.ops import batched_nms

from src.audit import compute_box_iou


def apply_postprocessing(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    labels: torch.Tensor,
    conf_thresh: float,
    nms_iou: float,
    max_detections: int = 100,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply confidence filtering and class-aware TorchVision batched_nms."""
    if boxes.numel() == 0:
        return boxes, scores, labels
    keep = scores >= conf_thresh
    boxes = boxes[keep]
    scores = scores[keep]
    labels = labels[keep]
    if boxes.numel() == 0:
        return boxes, scores, labels
    keep_nms = batched_nms(boxes, scores, labels, nms_iou)
    keep_nms = keep_nms[:max_detections]
    return boxes[keep_nms], scores[keep_nms], labels[keep_nms]


def compute_coco_metrics(
    gt_records: list[dict[str, Any]],
    pred_records: list[dict[str, Any]],
    class_map: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compute COCO mAP50-95, AP50, scale APs, and per-class AP using pycocotools."""
    categories = [
        {"id": int(info["id"]), "name": code}
        for code, info in sorted(class_map.items(), key=lambda x: int(x[1]["id"]))
    ]
    cat_id_to_code = {int(info["id"]): code for code, info in class_map.items()}

    images_coco: list[dict[str, Any]] = []
    annotations_coco: list[dict[str, Any]] = []
    img_id_to_int: dict[str, int] = {}
    ann_id = 1

    class_gt_counts: dict[str, int] = {code: 0 for code in class_map}
    for idx, rec in enumerate(gt_records, start=1):
        img_id_to_int[rec["image_id"]] = idx
        images_coco.append(
            {
                "id": idx,
                "file_name": rec["image_id"],
                "width": int(rec["width"]),
                "height": int(rec["height"]),
            }
        )
        for box, lbl in zip(rec["boxes"], rec["labels"]):
            x1, y1, x2, y2 = [float(v) for v in box]
            w = max(0.0, x2 - x1)
            h = max(0.0, y2 - y1)
            if w <= 0.0 or h <= 0.0:
                continue
            code = cat_id_to_code[int(lbl)]
            class_gt_counts[code] += 1
            annotations_coco.append(
                {
                    "id": ann_id,
                    "image_id": idx,
                    "category_id": int(lbl),
                    "bbox": [x1, y1, w, h],
                    "area": w * h,
                    "iscrowd": 0,
                }
            )
            ann_id += 1

    if len(annotations_coco) == 0:
        return {
            "map": None,
            "map_50": None,
            "map_75": None,
            "map_small": None,
            "map_medium": None,
            "map_large": None,
            "per_class": {
                code: {"ap_50_95": None, "ap_50": None, "gt_instances": 0}
                for code in class_map
            },
            "num_images": len(gt_records),
            "num_gt_instances": 0,
        }

    gt_dataset = {
        "info": {"description": "RDD2022 Evaluation"},
        "images": images_coco,
        "annotations": annotations_coco,
        "categories": categories,
    }

    dets_coco: list[dict[str, Any]] = []
    for pred in pred_records:
        img_int = img_id_to_int.get(pred["image_id"])
        if img_int is None:
            continue
        for box, score, lbl in zip(pred["boxes"], pred["scores"], pred["labels"]):
            x1, y1, x2, y2 = [float(v) for v in box]
            w = max(0.0, x2 - x1)
            h = max(0.0, y2 - y1)
            if w <= 0.0 or h <= 0.0:
                continue
            dets_coco.append(
                {
                    "image_id": img_int,
                    "category_id": int(lbl),
                    "bbox": [x1, y1, w, h],
                    "score": float(score),
                }
            )

    with redirect_stdout(io.StringIO()):
        coco_gt = COCO()
        coco_gt.dataset = gt_dataset
        coco_gt.createIndex()
        coco_dt = coco_gt.loadRes(dets_coco) if dets_coco else coco_gt.loadRes([])
        coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()

    stats = coco_eval.stats
    # precision tensor shape: [T=10, R=101, K=num_cats, A=4, M=3]
    prec = coco_eval.eval["precision"]
    per_class: dict[str, dict[str, Any]] = {}
    for k_idx, cat in enumerate(categories):
        code = cat["name"]
        gt_cnt = class_gt_counts[code]
        if gt_cnt == 0:
            per_class[code] = {"ap_50_95": None, "ap_50": None, "gt_instances": 0}
            continue
        # IoU=0.50:0.95, area=all (idx 0), maxDets=100 (idx 2)
        p_all = prec[:, :, k_idx, 0, 2]
        valid_all = p_all[p_all > -1]
        ap_all = float(np.mean(valid_all)) if valid_all.size > 0 else 0.0
        # IoU=0.50 (idx 0)
        p_50 = prec[0, :, k_idx, 0, 2]
        valid_50 = p_50[p_50 > -1]
        ap_50 = float(np.mean(valid_50)) if valid_50.size > 0 else 0.0
        per_class[code] = {
            "ap_50_95": ap_all,
            "ap_50": ap_50,
            "gt_instances": int(gt_cnt),
        }

    def _safe_stat(val: float) -> float | None:
        return None if val < 0 else float(val)

    return {
        "map": _safe_stat(stats[0]),
        "map_50": _safe_stat(stats[1]),
        "map_75": _safe_stat(stats[2]),
        "map_small": _safe_stat(stats[3]),
        "map_medium": _safe_stat(stats[4]),
        "map_large": _safe_stat(stats[5]),
        "per_class": per_class,
        "num_images": len(gt_records),
        "num_gt_instances": len(annotations_coco),
    }


def compute_operating_point_metrics(
    gt_records: list[dict[str, Any]],
    pred_records: list[dict[str, Any]],
    class_map: dict[str, dict[str, Any]],
    conf_thresh: float,
    nms_iou: float,
    match_iou: float = 0.50,
) -> dict[str, Any]:
    """Compute per-class Precision, Recall, F1 and Macro F1 at a fixed operating point."""
    pred_by_id = {p["image_id"]: p for p in pred_records}
    id_to_code = {int(info["id"]): code for code, info in class_map.items()}

    tp = {code: 0 for code in class_map}
    fp = {code: 0 for code in class_map}
    fn = {code: 0 for code in class_map}
    gt_cnt = {code: 0 for code in class_map}

    for rec in gt_records:
        img_id = rec["image_id"]
        gt_by_cls: dict[int, list[list[float]]] = {}
        for box, lbl in zip(rec["boxes"], rec["labels"]):
            gt_by_cls.setdefault(int(lbl), []).append([float(v) for v in box])
            gt_cnt[id_to_code[int(lbl)]] += 1

        pred = pred_by_id.get(img_id)
        if pred is not None and len(pred["boxes"]) > 0:
            b_t = torch.tensor(pred["boxes"], dtype=torch.float32)
            s_t = torch.tensor(pred["scores"], dtype=torch.float32)
            l_t = torch.tensor(pred["labels"], dtype=torch.int64)
            b_f, s_f, l_f = apply_postprocessing(b_t, s_t, l_t, conf_thresh, nms_iou)
            p_boxes = b_f.tolist()
            p_scores = s_f.tolist()
            p_labels = l_f.tolist()
        else:
            p_boxes, p_scores, p_labels = [], [], []

        pred_by_cls: dict[int, list[tuple[float, list[float]]]] = {}
        for pb, ps, pl in zip(p_boxes, p_scores, p_labels):
            pred_by_cls.setdefault(int(pl), []).append((float(ps), pb))

        for cid, code in id_to_code.items():
            gts = gt_by_cls.get(cid, [])
            preds = sorted(pred_by_cls.get(cid, []), key=lambda x: -x[0])
            matched = [False] * len(gts)
            for _, pb in preds:
                best_iou = 0.0
                best_idx = -1
                for gi, gb in enumerate(gts):
                    if matched[gi]:
                        continue
                    iou = compute_box_iou(pb, gb)
                    if iou >= match_iou and iou > best_iou:
                        best_iou = iou
                        best_idx = gi
                if best_idx >= 0:
                    matched[best_idx] = True
                    tp[code] += 1
                else:
                    fp[code] += 1
            fn[code] += sum(1 for m in matched if not m)

    per_class: dict[str, dict[str, Any]] = {}
    f1_values: list[float] = []
    for code in class_map:
        c_tp, c_fp, c_fn, c_gt = tp[code], fp[code], fn[code], gt_cnt[code]
        prec_denom = c_tp + c_fp
        precision = (c_tp / prec_denom) if prec_denom > 0 else (None if c_gt == 0 else 0.0)
        recall = (c_tp / c_gt) if c_gt > 0 else None
        if c_gt == 0:
            f1 = None
        elif precision is not None and recall is not None and (precision + recall) > 0:
            f1 = 2.0 * precision * recall / (precision + recall)
        else:
            f1 = 0.0
        if f1 is not None:
            f1_values.append(f1)
        per_class[code] = {
            "tp": c_tp,
            "fp": c_fp,
            "fn": c_fn,
            "gt_instances": c_gt,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    macro_f1 = float(np.mean(f1_values)) if f1_values else None
    return {
        "conf_thresh": conf_thresh,
        "nms_iou": nms_iou,
        "match_iou": match_iou,
        "macro_f1": macro_f1,
        "per_class": per_class,
    }
