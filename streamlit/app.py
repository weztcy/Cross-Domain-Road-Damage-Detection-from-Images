from __future__ import annotations

import html
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.audit import compute_box_iou
from src.config import load_config
from src.dataset import build_inference_transform
from src.metrics_utils import apply_postprocessing
from src.models import build_detector
from src.predict import CLASS_COLORS, predict_single_image


def resolve_artifact_path(rel_or_abs: str | Path) -> Path:
    """Resolve path relative to PROJECT_ROOT, handling legacy 'outputs/' prefixes."""
    p = Path(rel_or_abs)
    if p.is_absolute() and p.exists():
        return p
    rel = p.as_posix()
    candidates = [PROJECT_ROOT / rel]
    if rel.startswith("outputs/"):
        candidates.append(PROJECT_ROOT / rel[len("outputs/"):])
    if rel.startswith("outputs\\"):
        candidates.append(PROJECT_ROOT / rel[len("outputs\\"):])
    for cand in candidates:
        if cand.exists():
            return cand
    return candidates[0]


def resolve_dark_figure(filename: str) -> Path:
    """Return dark-theme figure from streamlit/figures_dark/, falling back to figures/."""
    dark_path = PROJECT_ROOT / "streamlit" / "figures_dark" / filename
    if dark_path.exists():
        return dark_path
    return resolve_artifact_path(f"figures/{filename}")


def load_json_file(rel_path: str | Path) -> Any:
    path = resolve_artifact_path(rel_path)
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def render_metric_card(title: str, value: str, subtitle: str) -> str:
    return (
        '<div style="border:1px solid rgba(148,163,184,0.22);'
        'background:rgba(17,24,39,0.7);border-radius:10px;padding:14px 16px;height:100%;">'
        f'<div style="font-size:0.82rem;color:#94a3b8;margin-bottom:6px;">{html.escape(title)}</div>'
        f'<div style="font-size:1.75rem;font-weight:700;color:#38bdf8;line-height:1.15;margin-bottom:6px;">{html.escape(value)}</div>'
        f'<div style="font-size:0.75rem;color:#94a3b8;word-break:break-word;">{html.escape(subtitle)}</div>'
        "</div>"
    )


def render_metric_row(cards: list[tuple[str, str, str]]) -> None:
    cols = st.columns(len(cards))
    for col, (title, val, sub) in zip(cols, cards):
        with col:
            st.markdown(render_metric_card(title, val, sub), unsafe_allow_html=True)


@st.cache_resource(show_spinner="Memuat model Faster R-CNN...")
def get_model_bundle() -> dict[str, Any]:
    cfg = load_config("configs/project.yaml")
    protocol = load_json_file("artifacts/evaluation/protocol.json")
    selected_exp = protocol["selected_experiment"]
    cand = protocol["candidates"][selected_exp]
    ckpt_path = resolve_artifact_path(cand["checkpoint_path"])
    if not ckpt_path.exists():
        ckpt_path = PROJECT_ROOT / "artifacts" / "runs" / cand["run_id"] / "best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint tidak ditemukan: {ckpt_path}")

    req = cfg["project"].get("device", "auto")
    device = torch.device("cuda" if (req == "auto" and torch.cuda.is_available()) else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_detector(cfg, load_pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    transform = build_inference_transform(cfg)
    return {
        "cfg": cfg,
        "protocol": protocol,
        "model": model,
        "device": device,
        "transform": transform,
    }


@st.cache_data(show_spinner=False)
def load_static_artifacts() -> dict[str, Any]:
    cfg = load_config("configs/project.yaml")
    protocol = load_json_file("artifacts/evaluation/protocol.json")
    comparison = load_json_file("artifacts/evaluation/holdout/cross_domain_comparison.json")
    holdout_in_var = load_json_file("artifacts/evaluation/holdout/holdout_in_domain/variant/metrics.json")
    holdout_drone_var = load_json_file("artifacts/evaluation/holdout/holdout_drone/variant/metrics.json")
    audit = load_json_file("artifacts/data/audit.json")
    prepare_summary = load_json_file("artifacts/data/prepared/prepare_summary.json")
    return {
        "cfg": cfg,
        "protocol": protocol,
        "comparison": comparison,
        "holdout_in_var": holdout_in_var,
        "holdout_drone_var": holdout_drone_var,
        "audit": audit,
        "prepare_summary": prepare_summary,
    }


@st.cache_data(show_spinner=False)
def load_splits_df() -> pd.DataFrame:
    splits_path = resolve_artifact_path("artifacts/data/splits.csv")
    return pd.read_csv(
        splits_path,
        usecols=["image_id", "domain", "split", "image_path", "width", "height", "num_valid_boxes", "is_negative"],
    )


@st.cache_data(show_spinner=False)
def load_holdout_gt_and_preds(split_name: str, experiment: str) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    gt_path = resolve_artifact_path(f"artifacts/data/prepared/{split_name}.jsonl")
    pred_path = resolve_artifact_path(f"artifacts/evaluation/holdout/{split_name}/{experiment}/predictions.jsonl")

    gt_records: list[dict[str, Any]] = []
    with gt_path.open("r", encoding="utf-8") as f:
        for line in f:
            gt_records.append(json.loads(line))

    preds_by_id: dict[str, dict[str, Any]] = {}
    with pred_path.open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            preds_by_id[rec["image_id"]] = rec
    return gt_records, preds_by_id


def draw_inspection_overlay(image_path: Path, detections: list[dict[str, Any]]) -> Image.Image:
    with Image.open(image_path) as raw:
        im = raw.convert("RGB")
    draw = ImageDraw.Draw(im)
    font = ImageFont.load_default()
    for det in detections:
        x1, y1, x2, y2 = det["bbox_xyxy"]
        code = det["class_code"]
        conf = det["confidence"]
        col = CLASS_COLORS.get(code, "#FFFFFF")
        draw.rectangle([x1, y1, x2, y2], outline=col, width=3)
        label_txt = f"{code} {conf:.2f}"
        tx = max(0.0, x1)
        ty = max(0.0, y1 - 14)
        draw.rectangle([tx, ty, tx + len(label_txt) * 6 + 6, ty + 13], fill="#111827")
        draw.text((tx + 3, ty + 1), label_txt, fill=col, font=font)
    return im


def draw_gt_vs_pred_overlay(
    image_path: Path,
    gt_boxes: list[list[float]],
    gt_codes: list[str],
    pred_boxes: list[list[float]],
    pred_codes: list[str],
    pred_scores: list[float],
) -> Image.Image:
    with Image.open(image_path) as raw:
        im = raw.convert("RGB")
    draw = ImageDraw.Draw(im)
    font = ImageFont.load_default()
    for box, code in zip(gt_boxes, gt_codes):
        x1, y1, x2, y2 = box
        draw.rectangle([x1, y1, x2, y2], outline="#00E676", width=3)
        txt = f"GT:{code}"
        draw.text((max(2.0, x1 + 2), max(2.0, y1 + 2)), txt, fill="#00E676", font=font)
    for box, code, sc in zip(pred_boxes, pred_codes, pred_scores):
        x1, y1, x2, y2 = box
        draw.rectangle([x1, y1, x2, y2], outline="#FFAB00", width=2)
        txt = f"{code} {sc:.2f}"
        draw.text((max(2.0, x1 + 2), max(2.0, y2 - 12)), txt, fill="#FFAB00", font=font)
    return im


def render_page_overview(artifacts: dict[str, Any]) -> None:
    proto = artifacts["protocol"]
    comp = artifacts["comparison"]
    in_var = artifacts["holdout_in_var"]
    drone_var = artifacts["holdout_drone_var"]

    selected_exp = proto["selected_experiment"]
    selected_run = proto["selected_run_id"]
    cand = proto["candidates"][selected_exp]
    val_sum = cand["validation_summary"]
    op = cand["operating_point"]
    sha_short = proto["splits_csv_sha256"][:12] + "..."

    st.title("Cross-Domain Road Damage Detection")
    st.caption(
        "Perbandingan detektor TorchVision Faster R-CNN pada domain pelatihan jalan raya (6 negara) "
        "vs domain drone yang disisihkan (China_Drone)."
    )

    badges = [
        f"Model Terpilih: {selected_exp} ({selected_run})",
        f"Arsitektur: {proto['model_architecture']}",
        f"Operating Point: conf ≥ {op['conf_thresh']}, NMS IoU = {op['nms_iou']}",
        f"Split SHA-256: {sha_short}",
    ]
    badge_html = " ".join(
        f'<span style="display:inline-block;border:1px solid #0284c7;background:rgba(14,165,233,0.12);'
        f'color:#38bdf8;border-radius:999px;padding:4px 12px;font-size:0.78rem;margin:0 8px 8px 0;">{html.escape(b)}</span>'
        for b in badges
    )
    st.markdown(badge_html, unsafe_allow_html=True)
    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

    delta_val = comp["shared_class_analysis"][selected_exp]["delta_shared_macro_ap"]
    render_metric_row(
        [
            (
                "Validation mAP50-95",
                f"{val_sum['map_50_95']:.4f}",
                f"AP50={val_sum['map_50']:.4f} | n={val_sum['num_images']:,} img",
            ),
            (
                "Holdout In-Domain mAP50-95",
                f"{in_var['summary']['map_50_95']:.4f}",
                f"AP50={in_var['summary']['map_50']:.4f} | F1={in_var['summary']['macro_f1_at_operating_point']:.4f}",
            ),
            (
                "Holdout Drone mAP50-95",
                f"{drone_var['summary']['map_50_95']:.4f}",
                f"AP50={drone_var['summary']['map_50']:.4f} | F1={drone_var['summary']['macro_f1_at_operating_point']:.4f}",
            ),
            (
                "Delta Shared Macro AP (Drone - In)",
                f"{delta_val:.4f}",
                "Kelas bersama: D00, D10, D20, D40",
            ),
        ]
    )

    st.subheader("Perbandingan Eksperimen: Baseline (Natural) vs Variant (Domain-Uniform)")
    comp_rows = []
    for row in comp["comparison_table"]:
        comp_rows.append(
            {
                "Eksperimen": row["experiment"],
                "Run ID": row["run_id"],
                "In mAP50-95": f"{row['in_domain_map_50_95']:.4f}",
                "In AP50": f"{row['in_domain_ap50']:.4f}",
                "In Macro F1": f"{row['in_domain_macro_f1']:.4f}",
                "Drone mAP50-95": f"{row['drone_map_50_95']:.4f}",
                "Drone AP50": f"{row['drone_ap50']:.4f}",
                "Drone Macro F1": f"{row['drone_macro_f1']:.4f}",
                "Delta Shared AP": f"{row['delta_shared_macro_ap']:.4f}",
            }
        )
    st.dataframe(pd.DataFrame(comp_rows), hide_index=True, use_container_width=True)

    st.subheader("Metrik per Kelas — Holdout In-Domain")
    in_rows = [
        {
            "Kode": c["class_code"],
            "Kategori": c["class_name"],
            "GT": int(c["gt_instances"]),
            "AP50-95": f"{c['ap_50_95']:.4f}",
            "AP50": f"{c['ap_50']:.4f}",
            "Precision": f"{c['precision']:.4f}",
            "Recall": f"{c['recall']:.4f}",
            "F1": f"{c['f1']:.4f}",
        }
        for c in in_var["per_class"]
    ]
    st.dataframe(pd.DataFrame(in_rows), hide_index=True, use_container_width=True)

    st.subheader("Metrik per Kelas — Holdout Drone (China_Drone)")
    dr_rows = [
        {
            "Kode": c["class_code"],
            "Kategori": c["class_name"],
            "GT": int(c["gt_instances"]),
            "AP50-95": f"{c['ap_50_95']:.4f}",
            "AP50": f"{c['ap_50']:.4f}",
            "Precision": f"{c['precision']:.4f}",
            "Recall": f"{c['recall']:.4f}",
            "F1": f"{c['f1']:.4f}",
        }
        for c in drone_var["per_class"]
    ]
    st.dataframe(pd.DataFrame(dr_rows), hide_index=True, use_container_width=True)

    st.subheader("Kurva Pelatihan & Perbandingan Holdout")
    c1, c2 = st.columns(2)
    with c1:
        f3 = resolve_dark_figure("03_training_curves.png")
        if f3.exists():
            st.image(str(f3), use_container_width=True)
    with c2:
        f4 = resolve_dark_figure("04_in_domain_vs_drone.png")
        if f4.exists():
            st.image(str(f4), use_container_width=True)


def render_page_inspection(artifacts: dict[str, Any], bundle: dict[str, Any]) -> None:
    cfg = bundle["cfg"]
    protocol = bundle["protocol"]
    class_map = protocol["evaluator"]["class_map"]
    selected_exp = protocol["selected_experiment"]
    op = protocol["candidates"][selected_exp]["operating_point"]

    st.title("Interactive Inspection & Upload")
    st.caption(
        "Unggah foto inspeksi jalan atau pilih contoh dataset per domain, filter kelas target, "
        "dan sesuaikan threshold confidence / NMS menggunakan checkpoint & preprocessing terverifikasi."
    )

    class_options = [f"{code} — {info['name']}" for code, info in class_map.items()]
    label_to_code = {f"{code} — {info['name']}": code for code, info in class_map.items()}

    f1, f2, f3 = st.columns([2.2, 1, 1])
    with f1:
        selected_labels = st.multiselect(
            "Filter Kelas Kerusakan",
            options=class_options,
            default=class_options,
        )
    with f2:
        conf_val = st.slider(
            "Confidence Threshold",
            min_value=0.05,
            max_value=0.95,
            value=float(op["conf_thresh"]),
            step=0.05,
        )
    with f3:
        nms_val = st.slider(
            "NMS IoU Threshold",
            min_value=0.10,
            max_value=0.90,
            value=float(op["nms_iou"]),
            step=0.05,
        )

    allowed_codes = {label_to_code[lbl] for lbl in selected_labels}
    splits_df = load_splits_df()
    domains = list(cfg["data"]["domains"])

    tab_sample, tab_upload = st.tabs(["Pilih Contoh Dataset per Domain", "Unggah Foto Sendiri"])
    with tab_sample:
        s1, s2 = st.columns(2)
        with s1:
            chosen_domain = st.selectbox("Domain Asal", options=domains, index=0)
        dom_df = splits_df[splits_df["domain"] == chosen_domain].copy()
        # Prioritize holdout splits first, then image_id ascending
        dom_df["split_rank"] = dom_df["split"].map(
            {"holdout_drone": 0, "holdout_in_domain": 1, "val": 2, "train": 3}
        ).fillna(4)
        dom_df = dom_df.sort_values(["split_rank", "image_id"]).head(250)
        sample_labels = [
            f"[{r['split']}] {r['image_id']} ({int(r['num_valid_boxes'])} GT)"
            for _, r in dom_df.iterrows()
        ]
        sample_map = {lbl: r for lbl, (_, r) in zip(sample_labels, dom_df.iterrows())}
        with s2:
            chosen_sample = st.selectbox("Pilih Gambar Contoh", options=sample_labels, index=0)

    with tab_upload:
        uploaded = st.file_uploader(
            "Unggah Foto Inspeksi Jalan (JPG, PNG, WEBP, BMP)",
            type=["jpg", "jpeg", "png", "webp", "bmp"],
        )

    temp_path: Path | None = None
    try:
        if uploaded is not None:
            suffix = Path(uploaded.name).suffix or ".jpg"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded.getbuffer())
                temp_path = Path(tmp.name)
            img_path = temp_path
            known_domain = "external_upload"
            rel_display = uploaded.name
        else:
            row = sample_map[chosen_sample]
            img_path = resolve_artifact_path(str(row["image_path"]))
            known_domain = str(row["domain"])
            rel_display = str(row["image_path"])

        if not img_path.exists():
            st.error(f"Berkas gambar tidak ditemukan: {img_path}")
            return

        res = predict_single_image(
            img_path=img_path,
            model=bundle["model"],
            protocol=protocol,
            cfg=cfg,
            device=bundle["device"],
            transform=bundle["transform"],
            conf_override=conf_val,
            nms_override=nms_val,
        )
        if res["status"] != "ok":
            st.error(res["error"])
            return

        filtered_dets = [d for d in res["detections"] if d["class_code"] in allowed_codes]
        top_conf = max((d["confidence"] for d in filtered_dets), default=None)
        top_conf_str = f"{top_conf:.3f}" if top_conf is not None else "—"

        render_metric_row(
            [
                ("Domain Diketahui", known_domain, rel_display),
                (
                    "Dimensi Asli",
                    f"{res['orig_width']} × {res['orig_height']} px",
                    "Koordinat output asli",
                ),
                (
                    "Total Deteksi",
                    str(len(filtered_dets)),
                    f"conf ≥ {conf_val:.2f}, NMS={nms_val:.2f}",
                ),
                (
                    "Confidence Tertinggi",
                    top_conf_str,
                    f"Kelas aktif: {len(allowed_codes)}",
                ),
            ]
        )

        st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
        col_orig, col_ov = st.columns(2)
        with col_orig:
            st.subheader("Foto Asli")
            with Image.open(img_path) as im_raw:
                st.image(im_raw.convert("RGB"), use_container_width=True)
        with col_ov:
            st.subheader("Overlay Deteksi (Ruang Piksel Asli)")
            ov_img = draw_inspection_overlay(img_path, filtered_dets)
            st.image(ov_img, use_container_width=True)

        st.subheader("Daftar Box, Kategori, dan Confidence")
        if filtered_dets:
            det_rows = [
                {
                    "Kelas": d["class_code"],
                    "Deskripsi": d["class_name"],
                    "Confidence": f"{d['confidence']:.4f}",
                    "xmin": f"{d['bbox_xyxy'][0]:.4f}",
                    "ymin": f"{d['bbox_xyxy'][1]:.4f}",
                    "xmax": f"{d['bbox_xyxy'][2]:.4f}",
                    "ymax": f"{d['bbox_xyxy'][3]:.4f}",
                }
                for d in filtered_dets
            ]
            st.dataframe(pd.DataFrame(det_rows), hide_index=True, use_container_width=True)
        else:
            st.info("Tidak ada deteksi pada threshold dan filter kelas saat ini.")
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink(missing_ok=True)


def match_sample_tp_fp_fn(
    gt_boxes: list[list[float]],
    gt_labels: list[int],
    pred_boxes: list[list[float]],
    pred_labels: list[int],
    match_iou: float = 0.50,
) -> tuple[int, int, int]:
    tp = 0
    fp = 0
    matched_gt: set[int] = set()
    for pb, pl in zip(pred_boxes, pred_labels):
        best_iou = 0.0
        best_gi = -1
        for gi, (gb, gl) in enumerate(zip(gt_boxes, gt_labels)):
            if gi in matched_gt or int(gl) != int(pl):
                continue
            iou = compute_box_iou(pb, gb)
            if iou >= match_iou and iou > best_iou:
                best_iou = iou
                best_gi = gi
        if best_gi >= 0:
            matched_gt.add(best_gi)
            tp += 1
        else:
            fp += 1
    fn = len(gt_boxes) - len(matched_gt)
    return tp, fp, fn


def render_page_explorer(artifacts: dict[str, Any]) -> None:
    proto = artifacts["protocol"]
    st.title("Per-Domain & Error Explorer")
    st.caption(
        "Analisis metrik per domain, pergeseran skala/sudut kamera, dan penelusuran contoh "
        "keberhasilan serta kegagalan (retak tipis, false positive, objek kecil drone)."
    )

    c1, c2 = st.columns(2)
    with c1:
        exp_choice = st.selectbox("Eksperimen", options=["variant", "baseline"], index=0)
    with c2:
        split_choice = st.selectbox(
            "Holdout Split", options=["holdout_in_domain", "holdout_drone"], index=0
        )

    metrics_json = load_json_file(
        f"artifacts/evaluation/holdout/{split_choice}/{exp_choice}/metrics.json"
    )
    per_domain = metrics_json["per_domain"]

    st.subheader(f"Ringkasan Domain — {split_choice} ({exp_choice})")
    dom_rows = []
    for dom_name in sorted(per_domain.keys()):
        d = per_domain[dom_name]
        dom_rows.append(
            {
                "Domain": d["domain"],
                "Gambar": int(d["num_images"]),
                "GT Box": int(d["num_gt_instances"]),
                "mAP50-95": f"{d['map_50_95']:.4f}",
                "AP50": f"{d['map_50']:.4f}",
                "Macro F1": f"{d['macro_f1']:.4f}",
                "Eksklusi Ambigu": int(d.get("excluded_ambiguous_domain_total", 0)),
            }
        )
    st.dataframe(pd.DataFrame(dom_rows), hide_index=True, use_container_width=True)

    gt_records, preds_by_id = load_holdout_gt_and_preds(split_choice, exp_choice)
    op = proto["candidates"][exp_choice]["operating_point"]
    conf_thresh = float(op["conf_thresh"])
    nms_iou = float(op["nms_iou"])
    id_to_code = {int(v["id"]): k for k, v in proto["evaluator"]["class_map"].items()}

    avail_domains = sorted({r["domain"] for r in gt_records})
    f1, f2, f3 = st.columns(3)
    with f1:
        filter_dom = st.selectbox("Filter Domain Sampel", options=avail_domains, index=0)
    with f2:
        case_type = st.selectbox(
            "Jenis Kasus",
            options=[
                "Semua Positif",
                "Berhasil (TP > 0, FP=0, FN=0)",
                "Ada Kesalahan (FP > 0 atau FN > 0)",
                "False Negative (FN > 0)",
                "False Positive (FP > 0)",
                "Negatif Terverifikasi (GT=0)",
            ],
            index=0,
        )
    with f3:
        num_show = st.slider("Jumlah Sampel Ditampilkan", min_value=2, max_value=8, value=4, step=2)

    matched_samples: list[dict[str, Any]] = []
    for rec in gt_records:
        if rec["domain"] != filter_dom:
            continue
        gt_boxes = rec["boxes"]
        gt_labels = rec["labels"]
        is_neg = len(gt_boxes) == 0

        if case_type == "Semua Positif" and is_neg:
            continue
        if case_type == "Negatif Terverifikasi (GT=0)" and not is_neg:
            continue

        pred = preds_by_id.get(rec["image_id"], {"boxes": [], "scores": [], "labels": []})
        if len(pred["boxes"]) > 0:
            bf, sf, lf = apply_postprocessing(
                torch.tensor(pred["boxes"], dtype=torch.float32),
                torch.tensor(pred["scores"], dtype=torch.float32),
                torch.tensor(pred["labels"], dtype=torch.int64),
                conf_thresh,
                nms_iou,
            )
            p_boxes = bf.tolist()
            p_scores = sf.tolist()
            p_labels = lf.tolist()
        else:
            p_boxes, p_scores, p_labels = [], [], []

        tp, fp, fn = match_sample_tp_fp_fn(gt_boxes, gt_labels, p_boxes, p_labels)

        if case_type == "Berhasil (TP > 0, FP=0, FN=0)" and not (tp > 0 and fp == 0 and fn == 0):
            continue
        if case_type == "Ada Kesalahan (FP > 0 atau FN > 0)" and not (fp > 0 or fn > 0):
            continue
        if case_type == "False Negative (FN > 0)" and fn == 0:
            continue
        if case_type == "False Positive (FP > 0)" and fp == 0:
            continue

        matched_samples.append(
            {
                "rec": rec,
                "p_boxes": p_boxes,
                "p_scores": p_scores,
                "p_codes": [id_to_code[int(lb)] for lb in p_labels],
                "tp": tp,
                "fp": fp,
                "fn": fn,
            }
        )
        if len(matched_samples) >= num_show:
            break

    if not matched_samples:
        st.info("Tidak ada sampel yang cocok dengan filter saat ini.")
    else:
        for i in range(0, len(matched_samples), 2):
            cols = st.columns(2)
            for col, item in zip(cols, matched_samples[i : i + 2]):
                rec = item["rec"]
                img_path = resolve_artifact_path(rec["image_path"])
                with col:
                    if img_path.exists():
                        ov = draw_gt_vs_pred_overlay(
                            image_path=img_path,
                            gt_boxes=rec["boxes"],
                            gt_codes=rec["class_codes"],
                            pred_boxes=item["p_boxes"],
                            pred_codes=item["p_codes"],
                            pred_scores=item["p_scores"],
                        )
                        cap = (
                            f"{rec['image_id']} | GT={len(rec['boxes'])}, Pred={len(item['p_boxes'])} | "
                            f"TP={item['tp']}, FP={item['fp']}, FN={item['fn']}\n"
                            "(Hijau=GT, Kuning=Pred)"
                        )
                        st.image(ov, caption=cap, use_container_width=True)

    st.subheader("Ringkasan Contoh Kesalahan Utama (05_error_examples.png)")
    f5 = resolve_dark_figure("05_error_examples.png")
    if f5.exists():
        st.image(str(f5), use_container_width=True)


def render_page_audit(artifacts: dict[str, Any]) -> None:
    audit = artifacts["audit"]
    prep = artifacts["prepare_summary"]
    leaks = prep["leakage_checks"]
    reconcile = prep["reconciliation"]

    st.title("Data Audit & Visualizations")
    st.caption(
        "Rekonsiliasi dataset RDD2022 (7 domain), aturan pembersihan label tambahan, "
        "pemeriksaan kebocoran split, dan seluruh grafik PNG wajib."
    )

    render_metric_row(
        [
            (
                "Total Gambar Train Mentah",
                f"{audit['total_paired_train_images']:,}",
                f"Unlabeled test: {audit['total_unlabeled_test_images']:,}",
            ),
            (
                "Gambar Valid",
                f"{audit['total_valid_images']:,}",
                f"Pos={audit['total_valid_positive_images']:,} | Neg={audit['total_valid_negative_images']:,}",
            ),
            (
                "Dieksklusi (Ambigu)",
                f"{audit['total_excluded_images']:,}",
                "Extra-only (Repair/D44/D50/dll)",
            ),
            (
                "Kebocoran Lintas Split",
                f"{leaks['cross_split_exact_sha256_leaks']} SHA / {leaks['cross_split_group_id_leaks']} Grp",
                f"Reconciled={reconcile['reconciled_match']}",
            ),
        ]
    )

    st.subheader("Statistik Audit per Domain")
    dom_stats = audit["domain_stats"]
    rows = []
    for dom in sorted(dom_stats.keys()):
        d = dom_stats[dom]
        tbc = d["target_box_counts"]
        rows.append(
            {
                "Domain": dom,
                "Raw Train": int(d["total_paired_train"]),
                "Valid Pos": int(d["valid_positive_images"]),
                "Valid Neg": int(d["valid_negative_images"]),
                "Excluded": int(d["excluded_images"]),
                "Valid Boxes": int(d["total_valid_target_boxes"]),
                "D00": int(tbc.get("D00", 0)),
                "D10": int(tbc.get("D10", 0)),
                "D20": int(tbc.get("D20", 0)),
                "D40": int(tbc.get("D40", 0)),
                "Test Unlabeled": int(d["test_images_unlabeled"]),
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    st.subheader("Grafik Wajib Pipeline")
    st.markdown("**01. Cakupan Domain dan Split**")
    f1 = resolve_dark_figure("01_domain_and_split_coverage.png")
    if f1.exists():
        st.image(str(f1), use_container_width=True)

    st.markdown("**02. Distribusi Kelas Kerusakan & Dukungan Holdout**")
    f2 = resolve_dark_figure("02_damage_class_distribution.png")
    if f2.exists():
        st.image(str(f2), use_container_width=True)


def main() -> None:
    st.set_page_config(
        page_title="RDD Cross-Domain",
        page_icon="🛣️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    artifacts = load_static_artifacts()
    proto = artifacts["protocol"]
    selected_run = proto["selected_run_id"]
    selected_exp = proto["selected_experiment"]
    device_name = "cuda" if torch.cuda.is_available() else "cpu"

    st.sidebar.title("🛣️ RDD Cross-Domain")
    page = st.sidebar.radio(
        "Navigasi Halaman",
        [
            "Overview & Cross-Domain Benchmark",
            "Interactive Inspection & Upload",
            "Per-Domain & Error Explorer",
            "Data Audit & Visualizations",
        ],
        index=0,
    )
    st.sidebar.markdown("---")
    st.sidebar.markdown(f"**Selected Run:** `{selected_run}`")
    st.sidebar.markdown(f"**Experiment:** `{selected_exp}`")
    st.sidebar.markdown(f"**Device:** `{device_name}`")
    st.sidebar.markdown("**Theme:** `Dark Mode`")

    if page == "Overview & Cross-Domain Benchmark":
        render_page_overview(artifacts)
    elif page == "Interactive Inspection & Upload":
        bundle = get_model_bundle()
        render_page_inspection(artifacts, bundle)
    elif page == "Per-Domain & Error Explorer":
        render_page_explorer(artifacts)
    else:
        render_page_audit(artifacts)


if __name__ == "__main__":
    main()
