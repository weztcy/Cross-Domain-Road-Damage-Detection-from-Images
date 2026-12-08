"""Stage 7: CLI inference and verification across single image, folders, missing paths, corrupt inputs, and empty detections."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageDraw, ImageFont, UnidentifiedImageError

from src.config import resolve_path, sha256_file, to_relative_posix
from src.dataset import build_inference_transform, map_boxes_to_original
from src.metrics_utils import apply_postprocessing
from src.models import build_detector


CLASS_COLORS = {
    "D00": "#00E5FF",
    "D10": "#FFAB00",
    "D20": "#FF3D71",
    "D40": "#00E676",
}


def _infer_source_domain(input_path: Path) -> str:
    """Infer RDD2022 source domain from path or filename prefix if from dataset."""
    parts = input_path.as_posix().split("/")
    for p in parts:
        if p.startswith("RDD2022_"):
            return p.replace("RDD2022_", "")
    domains = ["China_Drone", "China_MotorBike", "Czech", "India", "Japan", "Norway", "United_States"]
    for dom in domains:
        if dom in parts or input_path.name.startswith(f"{dom}_"):
            return dom
    return "external_upload"


def _unique_output_stem(img_path: Path, base_dir: Path | None) -> str:
    """Generate collision-free output filename stem for nested or same-named inputs."""
    if base_dir is not None:
        try:
            rel = img_path.resolve().relative_to(base_dir.resolve())
            sanitized = "__".join(rel.with_suffix("").parts)
            return sanitized
        except ValueError:
            pass
    short_hash = hashlib.sha1(img_path.as_posix().encode("utf-8")).hexdigest()[:8]
    return f"{img_path.stem}_{short_hash}"


def load_protocol_model(
    protocol_path: str | Path,
    cfg: dict[str, Any],
    device: torch.device | None = None,
) -> tuple[torch.nn.Module, dict[str, Any], torch.device]:
    """Load frozen protocol, verify checkpoint SHA-256, and return (model, protocol, device)."""
    p_path = resolve_path(protocol_path)
    with p_path.open("r", encoding="utf-8") as f:
        protocol = json.load(f)

    if device is None:
        req = cfg["project"].get("device", "auto")
        device = torch.device("cuda" if (req == "auto" and torch.cuda.is_available()) else "cpu")

    selected_exp = protocol["selected_experiment"]
    cand = protocol["candidates"][selected_exp]
    ckpt_path = resolve_path(cand["checkpoint_path"])
    actual_sha = sha256_file(ckpt_path)
    if actual_sha != cand["checkpoint_sha256"]:
        raise RuntimeError(
            f"Checkpoint SHA-256 mismatch for {ckpt_path}: expected {cand['checkpoint_sha256']} got {actual_sha}"
        )

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_detector(cfg, load_pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, protocol, device


def predict_single_image(
    img_path: Path,
    model: torch.nn.Module,
    protocol: dict[str, Any],
    cfg: dict[str, Any],
    device: torch.device,
    transform: Any,
    conf_override: float | None = None,
    nms_override: float | None = None,
) -> dict[str, Any]:
    """Run inference on one image file, returning boxes in original pixels or structured error."""
    selected_exp = protocol["selected_experiment"]
    op = protocol["candidates"][selected_exp]["operating_point"]
    conf_thresh = float(conf_override if conf_override is not None else op["conf_thresh"])
    nms_iou = float(nms_override if nms_override is not None else op["nms_iou"])
    class_map = protocol["evaluator"]["class_map"]
    id_to_code = {int(v["id"]): k for k, v in class_map.items()}
    id_to_name = {int(v["id"]): v["name"] for k, v in class_map.items()}

    supported_exts = {e.lower() for e in cfg["inference"]["supported_extensions"]}
    if not img_path.exists():
        return {
            "input_path": to_relative_posix(img_path),
            "status": "error",
            "error": "FileNotFoundError: Path does not exist",
            "detections": [],
            "count": 0,
        }
    if img_path.suffix.lower() not in supported_exts:
        return {
            "input_path": to_relative_posix(img_path),
            "status": "error",
            "error": f"UnsupportedFormatError: Extension '{img_path.suffix}' not in {sorted(supported_exts)}",
            "detections": [],
            "count": 0,
        }

    try:
        with Image.open(img_path) as im:
            orig_w, orig_h = im.size
            if max(orig_w, orig_h) > 1600 and getattr(im, "format", "") == "JPEG":
                im.draft("RGB", (1600, 1600))
            im.load()
            im_rgb = im.convert("RGB")
            img_t = transform(im_rgb)
    except (OSError, UnidentifiedImageError, ValueError) as exc:
        return {
            "input_path": to_relative_posix(img_path),
            "status": "error",
            "error": f"CorruptImageError: {type(exc).__name__}: {exc}",
            "detections": [],
            "count": 0,
        }

    res_h, res_w = int(img_t.shape[-2]), int(img_t.shape[-1])
    with torch.no_grad():
        outputs = model([img_t.to(device)])
    out = outputs[0]

    boxes_orig = map_boxes_to_original(
        out["boxes"].detach().cpu(),
        (res_h, res_w),
        (orig_h, orig_w),
    )
    scores_cpu = out["scores"].detach().cpu()
    labels_cpu = out["labels"].detach().cpu()

    bf, sf, lf = apply_postprocessing(boxes_orig, scores_cpu, labels_cpu, conf_thresh, nms_iou)

    detections: list[dict[str, Any]] = []
    for b, s, lb in zip(bf.tolist(), sf.tolist(), lf.tolist()):
        detections.append(
            {
                "class_id": int(lb),
                "class_code": id_to_code[int(lb)],
                "class_name": id_to_name[int(lb)],
                "confidence": round(float(s), 4),
                "bbox_xyxy": [round(float(x), 2) for x in b],
            }
        )

    return {
        "input_path": to_relative_posix(img_path),
        "source_domain": _infer_source_domain(img_path),
        "orig_width": int(orig_w),
        "orig_height": int(orig_h),
        "status": "ok",
        "error": "",
        "operating_point": {"conf_thresh": conf_thresh, "nms_iou": nms_iou},
        "count": len(detections),
        "detections": detections,
    }


def save_prediction_overlay(img_path: Path, pred: dict[str, Any], overlay_out: Path) -> None:
    """Draw predicted boxes and confidences onto original-resolution image."""
    with Image.open(img_path).convert("RGB") as im:
        draw = ImageDraw.Draw(im)
        font = ImageFont.load_default()
        for det in pred["detections"]:
            x1, y1, x2, y2 = det["bbox_xyxy"]
            code = det["class_code"]
            conf = det["confidence"]
            col = CLASS_COLORS.get(code, "#FFFFFF")
            draw.rectangle([x1, y1, x2, y2], outline=col, width=3)
            label_txt = f"{code} {conf:.2f}"
            tx = max(0.0, x1)
            ty = max(0.0, y1 - 12)
            draw.rectangle([tx, ty, tx + len(label_txt) * 6 + 4, ty + 12], fill="#111111")
            draw.text((tx + 2, ty + 1), label_txt, fill=col, font=font)
        overlay_out.parent.mkdir(parents=True, exist_ok=True)
        im.save(overlay_out)


def run_predict(
    cfg: dict[str, Any],
    protocol_path: str | Path,
    input_path: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Run CLI prediction on a single image or directory, preserving source files."""
    in_path = resolve_path(input_path)
    out_dir = resolve_path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    overlays_dir = out_dir / "overlays"
    overlays_dir.mkdir(parents=True, exist_ok=True)

    if not in_path.exists():
        summary = {
            "status": "error",
            "input": to_relative_posix(in_path),
            "error": f"InputNotFoundError: '{input_path}' does not exist.",
            "total_inputs": 0,
            "succeeded": 0,
            "failed": 1,
            "results": [],
        }
        with (out_dir / "predictions.json").open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"[predict] ERROR: {summary['error']}")
        return summary

    model, protocol, device = load_protocol_model(protocol_path, cfg)
    transform = build_inference_transform(cfg)

    if in_path.is_file():
        files = [in_path]
        base_dir = None
    else:
        files = sorted(p for p in in_path.rglob("*") if p.is_file())
        base_dir = in_path

    results: list[dict[str, Any]] = []
    for fpath in files:
        res = predict_single_image(fpath, model, protocol, cfg, device, transform)
        stem = _unique_output_stem(fpath, base_dir)
        if res["status"] == "ok":
            ov_path = overlays_dir / f"{stem}_overlay.png"
            save_prediction_overlay(fpath, res, ov_path)
            res["overlay_path"] = to_relative_posix(ov_path)
            per_json = out_dir / f"{stem}_prediction.json"
            with per_json.open("w", encoding="utf-8") as jf:
                json.dump(res, jf, indent=2)
            res["json_path"] = to_relative_posix(per_json)
        else:
            res["overlay_path"] = ""
            res["json_path"] = ""
        results.append(res)

    succeeded = sum(1 for r in results if r["status"] == "ok")
    failed = sum(1 for r in results if r["status"] != "ok")
    summary = {
        "status": "ok" if failed == 0 else ("partial" if succeeded > 0 else "error"),
        "protocol_path": to_relative_posix(resolve_path(protocol_path)),
        "selected_run_id": protocol["selected_run_id"],
        "selected_experiment": protocol["selected_experiment"],
        "total_inputs": len(results),
        "succeeded": succeeded,
        "failed": failed,
        "results": results,
    }
    with (out_dir / "predictions.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"[predict] Processed {len(results)} file(s): ok={succeeded}, failed={failed} -> {to_relative_posix(out_dir)}"
    )
    return summary
