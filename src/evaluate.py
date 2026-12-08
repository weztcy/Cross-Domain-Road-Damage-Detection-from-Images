"""Stage 5 & 6: Validation model selection, protocol freezing, and dual holdout evaluation."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pycocotools
import torch
from torch.utils.data import DataLoader

from src.config import resolve_path, set_seed, sha256_file, to_relative_posix
from src.dataset import RoadDamageDataset, detection_collate_fn, map_boxes_to_original
from src.metrics_utils import (
    apply_postprocessing,
    compute_coco_metrics,
    compute_operating_point_metrics,
)
from src.models import build_detector, describe_preprocessing


def _get_device(cfg: dict[str, Any]) -> torch.device:
    req = cfg["project"].get("device", "auto")
    if req == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(req)


def _run_inference_on_split(
    model: torch.nn.Module,
    dataset: RoadDamageDataset,
    cfg: dict[str, Any],
    device: torch.device,
    use_amp: bool,
) -> list[dict[str, Any]]:
    """Run deterministic inference on a dataset split, returning raw detections in original pixels."""
    batch_size = int(cfg["inference"].get("batch_size", 4))
    num_workers = int(cfg["project"].get("num_workers", 4))
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=detection_collate_fn,
    )
    model.eval()
    preds: list[dict[str, Any]] = []
    with torch.no_grad():
        for images, targets in loader:
            gpu_imgs = [im.to(device, non_blocking=True) for im in images]
            with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
                outputs = model(gpu_imgs)
            for out, tgt in zip(outputs, targets):
                boxes_orig = map_boxes_to_original(
                    out["boxes"].detach().cpu(),
                    tgt["resized_size"],
                    tgt["orig_size"],
                )
                preds.append(
                    {
                        "image_id": tgt["image_id"],
                        "domain": tgt["domain"],
                        "orig_height": int(tgt["orig_size"][0]),
                        "orig_width": int(tgt["orig_size"][1]),
                        "boxes": boxes_orig.tolist(),
                        "scores": out["scores"].detach().cpu().tolist(),
                        "labels": out["labels"].detach().cpu().tolist(),
                    }
                )
    return preds


def _filter_preds_at_operating_point(
    raw_preds: list[dict[str, Any]],
    conf_thresh: float,
    nms_iou: float,
    id_to_code: dict[int, str],
) -> list[dict[str, Any]]:
    filtered: list[dict[str, Any]] = []
    for p in raw_preds:
        if len(p["boxes"]) > 0:
            b_t = torch.tensor(p["boxes"], dtype=torch.float32)
            s_t = torch.tensor(p["scores"], dtype=torch.float32)
            l_t = torch.tensor(p["labels"], dtype=torch.int64)
            bf, sf, lf = apply_postprocessing(b_t, s_t, l_t, conf_thresh, nms_iou)
            boxes_l = bf.tolist()
            scores_l = sf.tolist()
            labels_l = lf.tolist()
        else:
            boxes_l, scores_l, labels_l = [], [], []
        filtered.append(
            {
                "image_id": p["image_id"],
                "domain": p["domain"],
                "orig_width": p["orig_width"],
                "orig_height": p["orig_height"],
                "boxes": boxes_l,
                "scores": scores_l,
                "labels": labels_l,
                "class_codes": [id_to_code[int(lb)] for lb in labels_l],
            }
        )
    return filtered


def _evaluate_split_full(
    gt_records: list[dict[str, Any]],
    raw_preds: list[dict[str, Any]],
    conf_thresh: float,
    nms_iou: float,
    cfg: dict[str, Any],
    audit_domain_stats: dict[str, Any],
) -> dict[str, Any]:
    """Compute overall, per-class, and per-domain metrics at a frozen operating point."""
    class_map = cfg["data"]["target_classes"]
    id_to_code = {int(v["id"]): k for k, v in class_map.items()}
    match_iou = float(cfg["evaluation"]["operating_point_iou"])

    # Note: COCO mAP integrates over all detections sorted by score after NMS
    preds_nms_only = _filter_preds_at_operating_point(raw_preds, 0.0, nms_iou, id_to_code)
    coco_overall = compute_coco_metrics(gt_records, preds_nms_only, class_map)
    op_overall = compute_operating_point_metrics(
        gt_records, raw_preds, class_map, conf_thresh=conf_thresh, nms_iou=nms_iou, match_iou=match_iou
    )

    per_class_rows: list[dict[str, Any]] = []
    for code in class_map:
        c_coco = coco_overall["per_class"][code]
        c_op = op_overall["per_class"][code]
        per_class_rows.append(
            {
                "class_code": code,
                "class_name": class_map[code]["name"],
                "gt_instances": c_coco["gt_instances"],
                "ap_50_95": c_coco["ap_50_95"],
                "ap_50": c_coco["ap_50"],
                "precision": c_op["precision"],
                "recall": c_op["recall"],
                "f1": c_op["f1"],
                "tp": c_op["tp"],
                "fp": c_op["fp"],
                "fn": c_op["fn"],
                "undefined_reason": "" if c_coco["gt_instances"] > 0 else "No ground-truth instances in split",
            }
        )

    # Per-domain breakdown
    domains = sorted({r["domain"] for r in gt_records})
    per_domain_rows: list[dict[str, Any]] = []
    per_domain_dict: dict[str, Any] = {}
    for dom in domains:
        dom_gt = [r for r in gt_records if r["domain"] == dom]
        dom_ids = {r["image_id"] for r in dom_gt}
        dom_raw = [p for p in raw_preds if p["image_id"] in dom_ids]
        dom_nms = [p for p in preds_nms_only if p["image_id"] in dom_ids]
        dom_coco = compute_coco_metrics(dom_gt, dom_nms, class_map)
        dom_op = compute_operating_point_metrics(
            dom_gt, dom_raw, class_map, conf_thresh=conf_thresh, nms_iou=nms_iou, match_iou=match_iou
        )
        dom_audit = audit_domain_stats.get(dom, {})
        row = {
            "domain": dom,
            "num_images": len(dom_gt),
            "num_gt_instances": dom_coco["num_gt_instances"],
            "map_50_95": dom_coco["map"],
            "map_50": dom_coco["map_50"],
            "macro_f1": dom_op["macro_f1"],
            "excluded_ambiguous_domain_total": dom_audit.get("excluded_images", 0),
        }
        per_domain_rows.append(row)
        per_domain_dict[dom] = {**row, "per_class": dom_coco["per_class"], "op_per_class": dom_op["per_class"]}

    preds_final = _filter_preds_at_operating_point(raw_preds, conf_thresh, nms_iou, id_to_code)
    return {
        "coco_overall": coco_overall,
        "operating_point_overall": op_overall,
        "per_class_rows": per_class_rows,
        "per_domain_rows": per_domain_rows,
        "per_domain": per_domain_dict,
        "predictions_at_operating_point": preds_final,
    }


def _save_eval_outputs(
    out_dir: Path,
    run_id: str,
    experiment: str,
    split_name: str,
    ckpt_path: Path,
    ckpt_sha: str,
    splits_sha: str,
    conf_thresh: float,
    nms_iou: float,
    eval_bundle: dict[str, Any],
    candidates_table: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    coco = eval_bundle["coco_overall"]
    op = eval_bundle["operating_point_overall"]

    metrics_payload = {
        "run_id": run_id,
        "experiment": experiment,
        "split": split_name,
        "checkpoint_path": to_relative_posix(ckpt_path),
        "checkpoint_sha256": ckpt_sha,
        "splits_csv_sha256": splits_sha,
        "operating_point": {"conf_thresh": conf_thresh, "nms_iou": nms_iou, "match_iou": op["match_iou"]},
        "summary": {
            "num_images": coco["num_images"],
            "num_gt_instances": coco["num_gt_instances"],
            "map_50_95": coco["map"],
            "map_50": coco["map_50"],
            "map_75": coco["map_75"],
            "map_small": coco["map_small"],
            "map_medium": coco["map_medium"],
            "map_large": coco["map_large"],
            "macro_f1_at_operating_point": op["macro_f1"],
        },
        "per_class": eval_bundle["per_class_rows"],
        "per_domain": eval_bundle["per_domain"],
    }

    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    with (out_dir / "per_class_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(eval_bundle["per_class_rows"][0].keys()))
        w.writeheader()
        w.writerows(eval_bundle["per_class_rows"])

    with (out_dir / "per_domain_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(eval_bundle["per_domain_rows"][0].keys()))
        w.writeheader()
        w.writerows(eval_bundle["per_domain_rows"])

    if candidates_table is not None and len(candidates_table) > 0:
        with (out_dir / "operating_point_candidates.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(candidates_table[0].keys()))
            w.writeheader()
            w.writerows(candidates_table)

    with (out_dir / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for p in eval_bundle["predictions_at_operating_point"]:
            f.write(json.dumps(p) + "\n")

    return metrics_payload


def run_evaluate_validation(cfg: dict[str, Any], run_ids: list[str]) -> dict[str, Any]:
    """Evaluate trained runs on validation, sweep operating points, and freeze protocol.json."""
    set_seed(int(cfg["project"]["seed"]))
    device = _get_device(cfg)
    prepared_dir = resolve_path(cfg["paths"]["prepared_dir"])
    runs_dir = resolve_path(cfg["paths"]["runs_dir"])
    eval_dir = resolve_path(cfg["paths"]["evaluation_dir"])
    audit_dir = resolve_path(cfg["paths"]["audit_dir"])

    splits_sha = sha256_file(audit_dir / "splits.csv")
    with (audit_dir / "audit.json").open("r", encoding="utf-8") as f:
        audit_summary = json.load(f)
    audit_dom_stats = audit_summary.get("domain_stats", {})

    val_ds = RoadDamageDataset(prepared_dir / "val.jsonl", cfg, is_train=False)
    gt_records = [
        {
            "image_id": r["image_id"],
            "domain": r["domain"],
            "width": r["width"],
            "height": r["height"],
            "boxes": r["boxes"],
            "labels": r["labels"],
        }
        for r in val_ds.records
    ]

    class_map = cfg["data"]["target_classes"]
    conf_candidates = [float(x) for x in cfg["evaluation"]["confidence_candidates"]]
    nms_candidates = [float(x) for x in cfg["evaluation"]["nms_iou_candidates"]]
    match_iou = float(cfg["evaluation"]["operating_point_iou"])

    candidate_protocols: dict[str, Any] = {}
    leaderboard: list[dict[str, Any]] = []

    for run_id in run_ids:
        run_dir = runs_dir / run_id
        ckpt_path = run_dir / "best.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing best checkpoint at {ckpt_path}")
        ckpt_sha = sha256_file(ckpt_path)
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        if ckpt.get("splits_csv_sha256") != splits_sha:
            raise RuntimeError(f"Split hash mismatch for run {run_id}!")
        experiment = ckpt.get("experiment", run_id)
        use_amp = bool(cfg["experiments"].get(experiment, {}).get("amp", True)) and device.type == "cuda"

        # Load run's last val_loss from metrics_per_epoch.csv for tie-breaking
        min_val_loss = float("inf")
        hist = ckpt.get("history", [])
        if hist:
            min_val_loss = min(float(h.get("val_loss", float("inf"))) for h in hist)

        model = build_detector(cfg, load_pretrained=False).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        raw_preds = _run_inference_on_split(model, val_ds, cfg, device, use_amp)

        # Sweep (conf_thresh, nms_iou) for operating point maximizing macro F1@0.50
        sweep_rows: list[dict[str, Any]] = []
        for nms_iou in nms_candidates:
            for conf_t in conf_candidates:
                op = compute_operating_point_metrics(
                    gt_records, raw_preds, class_map, conf_thresh=conf_t, nms_iou=nms_iou, match_iou=match_iou
                )
                sweep_rows.append(
                    {
                        "conf_thresh": conf_t,
                        "nms_iou": nms_iou,
                        "macro_f1": op["macro_f1"] if op["macro_f1"] is not None else 0.0,
                        "D00_f1": op["per_class"]["D00"]["f1"] or 0.0,
                        "D10_f1": op["per_class"]["D10"]["f1"] or 0.0,
                        "D20_f1": op["per_class"]["D20"]["f1"] or 0.0,
                        "D40_f1": op["per_class"]["D40"]["f1"] or 0.0,
                    }
                )

        # Sort by macro_f1 desc, tie-break by nms_iou == 0.50 preferred, then conf closest to 0.35
        sweep_rows.sort(
            key=lambda r: (
                -round(r["macro_f1"], 6),
                abs(r["nms_iou"] - 0.50),
                abs(r["conf_thresh"] - 0.35),
            )
        )
        best_op = sweep_rows[0]

        bundle = _evaluate_split_full(
            gt_records,
            raw_preds,
            conf_thresh=best_op["conf_thresh"],
            nms_iou=best_op["nms_iou"],
            cfg=cfg,
            audit_domain_stats=audit_dom_stats,
        )
        out_dir = eval_dir / "validation" / "val" / experiment
        metrics_payload = _save_eval_outputs(
            out_dir,
            run_id,
            experiment,
            "val",
            ckpt_path,
            ckpt_sha,
            splits_sha,
            best_op["conf_thresh"],
            best_op["nms_iou"],
            bundle,
            candidates_table=sweep_rows,
        )

        s = metrics_payload["summary"]
        leaderboard.append(
            {
                "run_id": run_id,
                "experiment": experiment,
                "map_50_95": s["map_50_95"] or 0.0,
                "map_50": s["map_50"] or 0.0,
                "macro_f1": s["macro_f1_at_operating_point"] or 0.0,
                "min_val_loss": min_val_loss,
                "conf_thresh": best_op["conf_thresh"],
                "nms_iou": best_op["nms_iou"],
            }
        )
        candidate_protocols[experiment] = {
            "run_id": run_id,
            "experiment": experiment,
            "checkpoint_path": to_relative_posix(ckpt_path),
            "checkpoint_sha256": ckpt_sha,
            "operating_point": {
                "conf_thresh": best_op["conf_thresh"],
                "nms_iou": best_op["nms_iou"],
                "match_iou": match_iou,
                "selection_criterion": "Maximize macro F1 at IoU 0.50 across target classes with GT",
            },
            "validation_summary": s,
        }
        print(
            f"[eval-val] {run_id} ({experiment}): mAP50-95={s['map_50_95']:.4f}, "
            f"AP50={s['map_50']:.4f}, macro_F1={s['macro_f1_at_operating_point']:.4f} "
            f"@ conf={best_op['conf_thresh']}, nms={best_op['nms_iou']}"
        )

    # Select winning model on combined validation mAP50-95 with deterministic tie-breakers
    leaderboard.sort(
        key=lambda r: (-round(r["map_50_95"], 6), -round(r["map_50"], 6), -round(r["macro_f1"], 6), r["min_val_loss"])
    )
    winner = leaderboard[0]

    protocol = {
        "protocol_version": "1.0",
        "splits_csv_path": to_relative_posix(audit_dir / "splits.csv"),
        "splits_csv_sha256": splits_sha,
        "selected_run_id": winner["run_id"],
        "selected_experiment": winner["experiment"],
        "selection_metric": cfg["evaluation"]["selection_metric"],
        "tie_breaker_rules": cfg["evaluation"]["tie_breaker"],
        "leaderboard": leaderboard,
        "evaluator": {
            "library": "pycocotools",
            "version": getattr(pycocotools, "__version__", "2.0.11"),
            "iou_thresholds": "0.50:0.05:0.95",
            "operating_point_iou": match_iou,
            "class_map": class_map,
        },
        "model_architecture": cfg["model"]["architecture"],
        "weights_source": cfg["model"]["weights_source"],
        "preprocessing": describe_preprocessing(cfg),
        "candidates": candidate_protocols,
        "holdout_splits": ["holdout_in_domain", "holdout_drone"],
        "frozen": True,
    }

    eval_dir.mkdir(parents=True, exist_ok=True)
    protocol_path = eval_dir / "protocol.json"
    with protocol_path.open("w", encoding="utf-8") as f:
        json.dump(protocol, f, indent=2)

    print(f"[eval-val] Selected winner: {winner['run_id']} ({winner['experiment']}). Frozen -> {protocol_path}")
    return protocol


def run_evaluate_holdout(cfg: dict[str, Any], protocol_path: str | Path) -> dict[str, Any]:
    """Evaluate all frozen candidates in protocol.json on holdout_in_domain and holdout_drone."""
    set_seed(int(cfg["project"]["seed"]))
    device = _get_device(cfg)
    p_path = resolve_path(protocol_path)
    with p_path.open("r", encoding="utf-8") as f:
        protocol = json.load(f)

    audit_dir = resolve_path(cfg["paths"]["audit_dir"])
    prepared_dir = resolve_path(cfg["paths"]["prepared_dir"])
    eval_dir = resolve_path(cfg["paths"]["evaluation_dir"])

    current_splits_sha = sha256_file(audit_dir / "splits.csv")
    if current_splits_sha != protocol["splits_csv_sha256"]:
        raise RuntimeError(
            f"splits.csv SHA-256 mismatch! Protocol={protocol['splits_csv_sha256']} vs current={current_splits_sha}"
        )

    with (audit_dir / "audit.json").open("r", encoding="utf-8") as f:
        audit_dom_stats = json.load(f).get("domain_stats", {})

    class_map = cfg["data"]["target_classes"]
    holdout_results: dict[str, dict[str, Any]] = {}

    for split_name in protocol["holdout_splits"]:
        ds = RoadDamageDataset(prepared_dir / f"{split_name}.jsonl", cfg, is_train=False)
        gt_records = [
            {
                "image_id": r["image_id"],
                "domain": r["domain"],
                "width": r["width"],
                "height": r["height"],
                "boxes": r["boxes"],
                "labels": r["labels"],
            }
            for r in ds.records
        ]
        holdout_results[split_name] = {}

        for exp_name, cand in protocol["candidates"].items():
            ckpt_path = resolve_path(cand["checkpoint_path"])
            ckpt_sha = sha256_file(ckpt_path)
            if ckpt_sha != cand["checkpoint_sha256"]:
                raise RuntimeError(f"Checkpoint SHA-256 mismatch for {exp_name}: {ckpt_path}")

            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            model = build_detector(cfg, load_pretrained=False).to(device)
            model.load_state_dict(ckpt["model_state_dict"])
            use_amp = bool(cfg["experiments"].get(exp_name, {}).get("amp", True)) and device.type == "cuda"

            raw_preds = _run_inference_on_split(model, ds, cfg, device, use_amp)
            conf_t = float(cand["operating_point"]["conf_thresh"])
            nms_iou = float(cand["operating_point"]["nms_iou"])

            bundle = _evaluate_split_full(
                gt_records,
                raw_preds,
                conf_thresh=conf_t,
                nms_iou=nms_iou,
                cfg=cfg,
                audit_domain_stats=audit_dom_stats,
            )
            out_dir = eval_dir / "holdout" / split_name / exp_name
            payload = _save_eval_outputs(
                out_dir,
                cand["run_id"],
                exp_name,
                split_name,
                ckpt_path,
                ckpt_sha,
                current_splits_sha,
                conf_t,
                nms_iou,
                bundle,
            )
            holdout_results[split_name][exp_name] = payload
            s = payload["summary"]
            print(
                f"[eval-holdout] {split_name} | {exp_name} ({cand['run_id']}): "
                f"mAP50-95={s['map_50_95']:.4f}, AP50={s['map_50']:.4f}, "
                f"macro_F1={s['macro_f1_at_operating_point']:.4f}"
            )

    # Cross-domain shared-class comparison
    comparison_rows: list[dict[str, Any]] = []
    shared_class_summary: dict[str, Any] = {}
    for exp_name in protocol["candidates"]:
        in_res = holdout_results["holdout_in_domain"][exp_name]
        dr_res = holdout_results["holdout_drone"][exp_name]

        in_cls = {r["class_code"]: r for r in in_res["per_class"]}
        dr_cls = {r["class_code"]: r for r in dr_res["per_class"]}
        shared_codes = [
            code
            for code in class_map
            if in_cls[code]["gt_instances"] > 0 and dr_cls[code]["gt_instances"] > 0
        ]

        in_shared_ap = float(np.mean([in_cls[c]["ap_50_95"] for c in shared_codes])) if shared_codes else None
        dr_shared_ap = float(np.mean([dr_cls[c]["ap_50_95"] for c in shared_codes])) if shared_codes else None
        in_shared_ap50 = float(np.mean([in_cls[c]["ap_50"] for c in shared_codes])) if shared_codes else None
        dr_shared_ap50 = float(np.mean([dr_cls[c]["ap_50"] for c in shared_codes])) if shared_codes else None

        shared_class_summary[exp_name] = {
            "shared_classes": shared_codes,
            "in_domain_shared_macro_ap": in_shared_ap,
            "drone_shared_macro_ap": dr_shared_ap,
            "delta_shared_macro_ap": (dr_shared_ap - in_shared_ap) if (in_shared_ap is not None and dr_shared_ap is not None) else None,
            "in_domain_shared_macro_ap50": in_shared_ap50,
            "drone_shared_macro_ap50": dr_shared_ap50,
            "per_class_delta": {
                c: {
                    "in_ap": in_cls[c]["ap_50_95"],
                    "drone_ap": dr_cls[c]["ap_50_95"],
                    "delta_ap": dr_cls[c]["ap_50_95"] - in_cls[c]["ap_50_95"],
                    "in_ap50": in_cls[c]["ap_50"],
                    "drone_ap50": dr_cls[c]["ap_50"],
                    "in_gt": in_cls[c]["gt_instances"],
                    "drone_gt": dr_cls[c]["gt_instances"],
                }
                for c in shared_codes
            },
        }
        comparison_rows.append(
            {
                "experiment": exp_name,
                "run_id": protocol["candidates"][exp_name]["run_id"],
                "in_domain_map_50_95": in_res["summary"]["map_50_95"],
                "in_domain_ap50": in_res["summary"]["map_50"],
                "in_domain_macro_f1": in_res["summary"]["macro_f1_at_operating_point"],
                "drone_map_50_95": dr_res["summary"]["map_50_95"],
                "drone_ap50": dr_res["summary"]["map_50"],
                "drone_macro_f1": dr_res["summary"]["macro_f1_at_operating_point"],
                "shared_classes": ",".join(shared_codes),
                "in_shared_macro_ap": in_shared_ap,
                "drone_shared_macro_ap": dr_shared_ap,
                "delta_shared_macro_ap": (dr_shared_ap - in_shared_ap) if (in_shared_ap is not None and dr_shared_ap is not None) else None,
            }
        )

    comp_out = {
        "selected_experiment": protocol["selected_experiment"],
        "selected_run_id": protocol["selected_run_id"],
        "comparison_table": comparison_rows,
        "shared_class_analysis": shared_class_summary,
    }
    comp_dir = eval_dir / "holdout"
    with (comp_dir / "cross_domain_comparison.json").open("w", encoding="utf-8") as f:
        json.dump(comp_out, f, indent=2)
    with (comp_dir / "cross_domain_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(comparison_rows[0].keys()))
        w.writeheader()
        w.writerows(comparison_rows)

    return comp_out
