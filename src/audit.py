"""Stage 2: Source data inventory, XML/image validation, duplicate hashing, and audit overlays."""

from __future__ import annotations

import csv
import json
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont, UnidentifiedImageError

from src.config import PROJECT_ROOT, resolve_path, sha256_file, to_relative_posix


CLASS_COLORS = {
    "D00": "#00E5FF",
    "D10": "#FFAB00",
    "D20": "#FF3D71",
    "D40": "#00E676",
    "Repair": "#B388FF",
    "D44": "#80D8FF",
    "D43": "#EA80FC",
    "D50": "#FFD180",
    "D01": "#FF80AB",
    "D11": "#FF8A65",
    "Block crack": "#CFD8DC",
    "D0w0": "#FF1744",
}


def compute_box_iou(a: list[float], b: list[float]) -> float:
    """Compute IoU between two [xmin, ymin, xmax, ymax] boxes."""
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def compute_dhash(img: Image.Image, hash_size: int = 8) -> int:
    """Compute 64-bit difference hash (dHash) from an already-opened PIL image."""
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    pixels = np.asarray(gray, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    bits = 0
    for val in diff.flatten():
        bits = (bits << 1) | int(bool(val))
    return bits


def hamming_distance(h1: int, h2: int) -> int:
    """Hamming distance between two 64-bit integer hashes."""
    return (h1 ^ h2).bit_count()


def _load_manifests(manifests_dir: Path) -> dict[str, str]:
    """Load SHA-256 digests from dataset/manifests/RDD2022_*.json."""
    hashes: dict[str, str] = {}
    for mf in sorted(manifests_dir.glob("RDD2022_*.json")):
        with mf.open("r", encoding="utf-8") as f:
            data = json.load(f)
        for rel_path, digest in data.items():
            hashes[rel_path.replace("\\", "/")] = digest
    return hashes


def _audit_single_sample(
    task: tuple[str, Path, Path, dict[str, str], dict[str, Any]],
) -> dict[str, Any]:
    """Audit one (domain, img_path, xml_path) pair deterministically."""
    domain, img_path, xml_path, manifest_hashes, cfg = task
    data_cfg = cfg["data"]
    target_map: dict[str, dict[str, Any]] = data_cfg["target_classes"]
    ambig_labels = set(data_cfg["ambiguous_extra_labels"])
    cleaning = data_cfg["cleaning_rules"]
    iou_thresh = float(cleaning["ambiguous_overlap_iou_threshold"])
    min_side = float(cleaning["min_box_side_px"])

    stem = img_path.stem
    image_id = f"{domain}__{stem}"
    rel_img = to_relative_posix(img_path, PROJECT_ROOT)
    rel_xml = to_relative_posix(xml_path, PROJECT_ROOT)
    manifest_img_key = f"{domain}/train/images/{img_path.name}"
    manifest_xml_key = f"{domain}/train/annotations/xmls/{xml_path.name}"

    issues: list[dict[str, Any]] = []
    record: dict[str, Any] = {
        "image_id": image_id,
        "domain": domain,
        "stem": stem,
        "image_path": rel_img,
        "xml_path": rel_xml,
        "image_sha256": manifest_hashes.get(manifest_img_key) or sha256_file(img_path),
        "xml_sha256": manifest_hashes.get(manifest_xml_key) or sha256_file(xml_path),
        "dhash": None,
        "width": 0,
        "height": 0,
        "xml_width": 0,
        "xml_height": 0,
        "filename_match": True,
        "image_readable": False,
        "target_boxes": [],
        "extra_boxes": [],
        "raw_object_count": 0,
        "dropped_box_count": 0,
        "repaired_box_count": 0,
        "edge_box_count": 0,
        "starts_at_1_count": 0,
        "status": "valid",
        "exclude_reason": "",
    }

    # Verify image readability, true dimensions, and compute perceptual dHash
    try:
        with Image.open(img_path) as im:
            im.load()
            w, h = im.size
            record["width"] = int(w)
            record["height"] = int(h)
            record["image_readable"] = True
            record["dhash"] = f"{compute_dhash(im):016x}"
    except (OSError, UnidentifiedImageError, ValueError) as exc:
        record["status"] = "excluded"
        record["exclude_reason"] = f"corrupt_image:{type(exc).__name__}"
        issues.append(
            {
                "image_id": image_id,
                "domain": domain,
                "issue_type": "corrupt_image",
                "decision": "exclude_image",
                "reason": str(exc),
                "source_path": rel_img,
            }
        )
        return {"record": record, "issues": issues}

    # Parse XML
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
    except ET.ParseError as exc:
        record["status"] = "excluded"
        record["exclude_reason"] = f"corrupt_xml:{exc}"
        issues.append(
            {
                "image_id": image_id,
                "domain": domain,
                "issue_type": "corrupt_xml",
                "decision": "exclude_image",
                "reason": str(exc),
                "source_path": rel_xml,
            }
        )
        return {"record": record, "issues": issues}

    xml_filename = (root.findtext("filename") or "").strip()
    if xml_filename and xml_filename != img_path.name:
        record["filename_match"] = False
        issues.append(
            {
                "image_id": image_id,
                "domain": domain,
                "issue_type": "filename_mismatch",
                "decision": "keep_paired_by_stem",
                "reason": f"XML filename={xml_filename} vs image={img_path.name}",
                "source_path": rel_xml,
            }
        )

    size_node = root.find("size")
    if size_node is not None:
        xw = int(float(size_node.findtext("width") or 0))
        xh = int(float(size_node.findtext("height") or 0))
        record["xml_width"] = xw
        record["xml_height"] = xh
        if (xw, xh) != (record["width"], record["height"]):
            issues.append(
                {
                    "image_id": image_id,
                    "domain": domain,
                    "issue_type": "dimension_mismatch",
                    "decision": "use_actual_image_dimensions",
                    "reason": f"XML size=({xw},{xh}) vs actual=({record['width']},{record['height']})",
                    "source_path": rel_xml,
                }
            )

    img_w = float(record["width"])
    img_h = float(record["height"])

    raw_targets: list[dict[str, Any]] = []
    raw_extras: list[dict[str, Any]] = []

    objs = root.findall("object")
    record["raw_object_count"] = len(objs)

    for idx, obj in enumerate(objs):
        label = (obj.findtext("name") or "").strip()
        bb = obj.find("bndbox")
        if bb is None:
            record["dropped_box_count"] += 1
            issues.append(
                {
                    "image_id": image_id,
                    "domain": domain,
                    "issue_type": "missing_bndbox",
                    "decision": "drop_box",
                    "reason": f"object#{idx} ({label}) has no bndbox",
                    "source_path": rel_xml,
                }
            )
            continue

        xmin = float(bb.findtext("xmin") or 0.0)
        ymin = float(bb.findtext("ymin") or 0.0)
        xmax = float(bb.findtext("xmax") or 0.0)
        ymax = float(bb.findtext("ymax") or 0.0)

        if xmin == 1.0 or ymin == 1.0:
            record["starts_at_1_count"] += 1

        if xmin <= 1.0 or ymin <= 1.0 or xmax >= img_w or ymax >= img_h:
            record["edge_box_count"] += 1

        # Check OOB
        if xmin < 0.0 or ymin < 0.0 or xmax > img_w or ymax > img_h:
            if cleaning["clip_oob_boxes"]:
                orig = (xmin, ymin, xmax, ymax)
                xmin = max(0.0, min(img_w, xmin))
                ymin = max(0.0, min(img_h, ymin))
                xmax = max(0.0, min(img_w, xmax))
                ymax = max(0.0, min(img_h, ymax))
                record["repaired_box_count"] += 1
                issues.append(
                    {
                        "image_id": image_id,
                        "domain": domain,
                        "issue_type": "oob_box",
                        "decision": "clip_to_image_bounds",
                        "reason": f"object#{idx} {label} {orig} -> {(xmin, ymin, xmax, ymax)}",
                        "source_path": rel_xml,
                    }
                )

        # Check non-positive area / degenerate side
        if (xmax - xmin) < min_side or (ymax - ymin) < min_side:
            record["dropped_box_count"] += 1
            issues.append(
                {
                    "image_id": image_id,
                    "domain": domain,
                    "issue_type": "non_positive_area_box",
                    "decision": "drop_invalid_box",
                    "reason": f"object#{idx} {label} bbox=({xmin},{ymin},{xmax},{ymax})",
                    "source_path": rel_xml,
                }
            )
            continue

        entry = {
            "raw_label": label,
            "bbox": [xmin, ymin, xmax, ymax],
            "area": (xmax - xmin) * (ymax - ymin),
            "truncated": int(float(obj.findtext("truncated") or 0)),
            "difficult": int(float(obj.findtext("difficult") or 0)),
        }
        if label in target_map:
            entry["class_id"] = int(target_map[label]["id"])
            entry["class_code"] = label
            raw_targets.append(entry)
        else:
            entry["is_ambiguous"] = label in ambig_labels
            raw_extras.append(entry)

    # Handle ambiguous overlap between target boxes and ambiguous surface-damage extra boxes
    ambig_boxes = [e["bbox"] for e in raw_extras if e["is_ambiguous"]]
    kept_targets: list[dict[str, Any]] = []
    for t in raw_targets:
        overlapped = False
        max_ov = 0.0
        for ab in ambig_boxes:
            ov = compute_box_iou(t["bbox"], ab)
            if ov >= iou_thresh:
                overlapped = True
                max_ov = max(max_ov, ov)
        if overlapped and cleaning["ambiguous_overlap_policy"] == "drop_overlapping_target_box":
            record["dropped_box_count"] += 1
            issues.append(
                {
                    "image_id": image_id,
                    "domain": domain,
                    "issue_type": "ambiguous_extra_overlap",
                    "decision": "drop_overlapping_target_box",
                    "reason": f"{t['class_code']} bbox={t['bbox']} overlaps ambiguous label with IoU={max_ov:.3f}",
                    "source_path": rel_xml,
                }
            )
        else:
            kept_targets.append(t)

    record["target_boxes"] = kept_targets
    record["extra_boxes"] = raw_extras

    # Image-level policy:
    # 1. If raw XML had objects, but zero valid target boxes remain AND extra boxes exist -> extra_only -> exclude
    # 2. If raw XML had objects, all were invalid boxes and zero extra boxes -> exclude (degenerate empty)
    # 3. If raw XML had 0 objects -> verified negative -> keep!
    if record["raw_object_count"] == 0:
        record["status"] = "valid_negative"
    elif len(kept_targets) == 0 and len(raw_extras) > 0:
        if cleaning["exclude_extra_only_images"]:
            record["status"] = "excluded"
            record["exclude_reason"] = "extra_only_ambiguous"
            extra_names = sorted({e["raw_label"] for e in raw_extras})
            issues.append(
                {
                    "image_id": image_id,
                    "domain": domain,
                    "issue_type": "extra_only_image",
                    "decision": "exclude_extra_only",
                    "reason": f"No valid target boxes; contains out-of-taxonomy labels {extra_names}",
                    "source_path": rel_xml,
                }
            )
        else:
            record["status"] = "valid_negative"
    elif len(kept_targets) == 0 and record["raw_object_count"] > 0:
        record["status"] = "excluded"
        record["exclude_reason"] = "no_valid_boxes_after_cleaning"
        issues.append(
            {
                "image_id": image_id,
                "domain": domain,
                "issue_type": "empty_after_cleaning",
                "decision": "exclude_image",
                "reason": "All raw annotations were invalid/dropped",
                "source_path": rel_xml,
            }
        )
    else:
        record["status"] = "valid_positive"

    return {"record": record, "issues": issues}


def draw_audit_overlay(
    record: dict[str, Any],
    out_path: Path,
    subtitle: str,
) -> None:
    """Render GT + extra boxes onto original image and save overlay PNG."""
    img_path = resolve_path(record["image_path"])
    with Image.open(img_path).convert("RGB") as im:
        draw = ImageDraw.Draw(im)
        font = ImageFont.load_default()
        # Draw extra boxes dashed/muted first
        for ex in record["extra_boxes"]:
            x1, y1, x2, y2 = ex["bbox"]
            col = CLASS_COLORS.get(ex["raw_label"], "#B0BEC5")
            draw.rectangle([x1, y1, x2, y2], outline=col, width=2)
            draw.text((x1 + 2, max(0.0, y1 - 12)), f"EXTRA:{ex['raw_label']}", fill=col, font=font)
        # Draw target boxes boldly
        for tb in record["target_boxes"]:
            x1, y1, x2, y2 = tb["bbox"]
            col = CLASS_COLORS.get(tb["class_code"], "#FFFFFF")
            draw.rectangle([x1, y1, x2, y2], outline=col, width=3)
            draw.text((x1 + 2, max(0.0, y1 - 12)), tb["class_code"], fill=col, font=font)
        # Header banner
        banner = f"{record['image_id']} | {subtitle} | targets={len(record['target_boxes'])} extras={len(record['extra_boxes'])}"
        draw.rectangle([0, 0, im.width, 20], fill="#111111")
        draw.text((4, 4), banner, fill="#FFFFFF", font=font)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        im.save(out_path)


def run_audit(cfg: dict[str, Any]) -> dict[str, Any]:
    """Execute full Stage 2 audit across all 7 RDD2022 domains."""
    raw_dir = resolve_path(cfg["paths"]["raw_dir"])
    manifests_dir = resolve_path(cfg["paths"]["manifests_dir"])
    audit_dir = resolve_path(cfg["paths"]["audit_dir"])
    audit_dir.mkdir(parents=True, exist_ok=True)

    manifest_hashes = _load_manifests(manifests_dir)

    tasks: list[tuple[str, Path, Path, dict[str, str], dict[str, Any]]] = []
    test_image_counts: dict[str, int] = {}
    pairing_issues: list[dict[str, Any]] = []

    for domain in cfg["data"]["domains"]:
        pkg_root = raw_dir / f"RDD2022_{domain}" / domain
        train_img_dir = pkg_root / "train" / "images"
        train_xml_dir = pkg_root / "train" / "annotations" / "xmls"
        test_img_dir = pkg_root / "test" / "images"

        test_imgs = sorted(test_img_dir.glob("*.jpg")) if test_img_dir.exists() else []
        test_image_counts[domain] = len(test_imgs)

        imgs_by_stem = {p.stem: p for p in sorted(train_img_dir.glob("*.jpg"))}
        xmls_by_stem = {p.stem: p for p in sorted(train_xml_dir.glob("*.xml"))}

        only_imgs = sorted(set(imgs_by_stem) - set(xmls_by_stem))
        only_xmls = sorted(set(xmls_by_stem) - set(imgs_by_stem))
        for stem in only_imgs:
            pairing_issues.append(
                {
                    "image_id": f"{domain}__{stem}",
                    "domain": domain,
                    "issue_type": "missing_xml",
                    "decision": "exclude_unpaired",
                    "reason": "Train image has no matching XML",
                    "source_path": to_relative_posix(imgs_by_stem[stem]),
                }
            )
        for stem in only_xmls:
            pairing_issues.append(
                {
                    "image_id": f"{domain}__{stem}",
                    "domain": domain,
                    "issue_type": "missing_image",
                    "decision": "exclude_unpaired",
                    "reason": "Train XML has no matching image",
                    "source_path": to_relative_posix(xmls_by_stem[stem]),
                }
            )

        for stem in sorted(set(imgs_by_stem) & set(xmls_by_stem)):
            tasks.append((domain, imgs_by_stem[stem], xmls_by_stem[stem], manifest_hashes, cfg))

    print(f"[audit] Auditing {len(tasks)} paired train samples across {len(cfg['data']['domains'])} domains...")
    records: list[dict[str, Any]] = []
    all_issues: list[dict[str, Any]] = list(pairing_issues)

    with ThreadPoolExecutor(max_workers=12) as pool:
        for res in pool.map(_audit_single_sample, tasks, chunksize=64):
            records.append(res["record"])
            all_issues.extend(res["issues"])

    # Exact SHA-256 duplicate audit across all records
    sha_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        sha_groups[rec["image_sha256"]].append(rec)
    exact_dup_groups = [grp for grp in sha_groups.values() if len(grp) > 1]
    for grp in exact_dup_groups:
        ids = [g["image_id"] for g in grp]
        for g in grp:
            all_issues.append(
                {
                    "image_id": g["image_id"],
                    "domain": g["domain"],
                    "issue_type": "exact_duplicate_sha256",
                    "decision": "group_together_in_prepare",
                    "reason": f"Shares SHA-256 {g['image_sha256'][:12]} with {ids}",
                    "source_path": g["image_path"],
                }
            )

    # Near-duplicate dHash scan within each domain & cross-domain (bucketed by 16-bit prefix for speed)
    near_thresh = int(cfg["splits"]["near_dup_hamming_threshold"])
    near_dup_pairs: list[dict[str, Any]] = []
    valid_hash_recs = [r for r in records if r["dhash"] is not None]
    # Exact dHash matches + same-domain sliding window sequence check
    dhash_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in valid_hash_recs:
        dhash_buckets[r["dhash"][:4]].append(r)

    seen_pairs: set[tuple[str, str]] = set()
    for r in valid_hash_recs:
        h_int = int(r["dhash"], 16)
        # Check prefix bucket & immediate 1-char neighbors? Wait: exact prefix bucket catches identical/very close;
        # also check sequential neighbors within +/- 5 frames in same domain!
        for cand in dhash_buckets[r["dhash"][:4]]:
            if cand["image_id"] <= r["image_id"]:
                continue
            if cand["image_sha256"] == r["image_sha256"]:
                continue
            dist = hamming_distance(h_int, int(cand["dhash"], 16))
            if dist <= near_thresh:
                pair = (r["image_id"], cand["image_id"])
                if pair not in seen_pairs:
                    seen_pairs.add(pair)
                    near_dup_pairs.append(
                        {
                            "image_a": r["image_id"],
                            "image_b": cand["image_id"],
                            "hamming_distance": dist,
                            "same_domain": r["domain"] == cand["domain"],
                        }
                    )

    # Check consecutive frames in same domain for visual similarity (dhash <= near_thresh)
    by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in valid_hash_recs:
        by_dom[r["domain"]].append(r)
    for dom, dom_recs in by_dom.items():
        dom_recs.sort(key=lambda x: x["stem"])
        for i in range(len(dom_recs)):
            hi = int(dom_recs[i]["dhash"], 16)
            for j in range(i + 1, min(i + 6, len(dom_recs))):
                hj = int(dom_recs[j]["dhash"], 16)
                dist = hamming_distance(hi, hj)
                if dist <= near_thresh:
                    pair = tuple(sorted((dom_recs[i]["image_id"], dom_recs[j]["image_id"])))
                    if pair not in seen_pairs and dom_recs[i]["image_sha256"] != dom_recs[j]["image_sha256"]:
                        seen_pairs.add(pair)
                        near_dup_pairs.append(
                            {
                                "image_a": pair[0],
                                "image_b": pair[1],
                                "hamming_distance": dist,
                                "same_domain": True,
                            }
                        )

    for pair in near_dup_pairs[:500]:
        all_issues.append(
            {
                "image_id": pair["image_a"],
                "domain": pair["image_a"].split("__")[0],
                "issue_type": "near_duplicate_candidate",
                "decision": "group_same_domain_or_review",
                "reason": f"dHash hamming={pair['hamming_distance']} with {pair['image_b']}",
                "source_path": "",
            }
        )

    # Per-domain statistics
    domain_stats: dict[str, Any] = {}
    for dom in cfg["data"]["domains"]:
        dom_recs = [r for r in records if r["domain"] == dom]
        valid_pos = [r for r in dom_recs if r["status"] == "valid_positive"]
        valid_neg = [r for r in dom_recs if r["status"] == "valid_negative"]
        excluded = [r for r in dom_recs if r["status"] == "excluded"]

        target_counts = Counter()
        extra_counts = Counter()
        areas: list[float] = []
        rel_areas: list[float] = []
        coco_scales = Counter()

        for r in dom_recs:
            img_area = max(1.0, float(r["width"] * r["height"]))
            if r["status"] != "excluded":
                for tb in r["target_boxes"]:
                    target_counts[tb["class_code"]] += 1
                    a = tb["area"]
                    areas.append(a)
                    rel_areas.append(a / img_area)
                    if a < 32 * 32:
                        coco_scales["small_<32^2"] += 1
                    elif a < 96 * 96:
                        coco_scales["medium_32^2_96^2"] += 1
                    else:
                        coco_scales["large_>=96^2"] += 1
            for ex in r["extra_boxes"]:
                extra_counts[ex["raw_label"]] += 1

        area_stats = {}
        if areas:
            arr = np.array(areas, dtype=np.float64)
            rarr = np.array(rel_areas, dtype=np.float64)
            area_stats = {
                "min_px2": float(np.min(arr)),
                "median_px2": float(np.median(arr)),
                "mean_px2": float(np.mean(arr)),
                "p90_px2": float(np.percentile(arr, 90)),
                "max_px2": float(np.max(arr)),
                "median_rel_area": float(np.median(rarr)),
                "coco_scale_counts": dict(coco_scales),
            }

        domain_stats[dom] = {
            "total_paired_train": len(dom_recs),
            "test_images_unlabeled": test_image_counts[dom],
            "valid_positive_images": len(valid_pos),
            "valid_negative_images": len(valid_neg),
            "valid_total_images": len(valid_pos) + len(valid_neg),
            "excluded_images": len(excluded),
            "exclude_reasons": dict(Counter(r["exclude_reason"] for r in excluded)),
            "target_box_counts": {k: int(target_counts.get(k, 0)) for k in cfg["data"]["target_classes"]},
            "total_valid_target_boxes": int(sum(target_counts.values())),
            "extra_box_counts": dict(extra_counts),
            "dropped_box_count": int(sum(r["dropped_box_count"] for r in dom_recs)),
            "repaired_box_count": int(sum(r["repaired_box_count"] for r in dom_recs)),
            "edge_box_count": int(sum(r["edge_box_count"] for r in dom_recs)),
            "starts_at_1_count": int(sum(r["starts_at_1_count"] for r in dom_recs)),
            "box_area_stats": area_stats,
        }

    # Write issues.csv
    issues_path = audit_dir / "issues.csv"
    fieldnames = ["image_id", "domain", "issue_type", "decision", "reason", "source_path"]
    with issues_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in all_issues:
            writer.writerow(row)

    # Write detailed audit records JSONL for prepare.py (keeps audit.json compact & readable)
    records_path = audit_dir / "audit_records.jsonl"
    with records_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    # Generate mandatory audit overlays
    overlays_dir = audit_dir / "audit_overlays"
    overlay_manifest: list[dict[str, str]] = []

    def _save_first_matching(name: str, subtitle: str, pred) -> None:
        for r in records:
            if pred(r):
                out_p = overlays_dir / f"{name}.png"
                draw_audit_overlay(r, out_p, subtitle)
                overlay_manifest.append({"name": name, "image_id": r["image_id"], "path": to_relative_posix(out_p)})
                return

    for code in cfg["data"]["target_classes"]:
        _save_first_matching(
            f"target_{code}",
            f"Target class {code}",
            lambda r, c=code: r["status"] == "valid_positive" and any(b["class_code"] == c for b in r["target_boxes"]),
        )
    _save_first_matching(
        "thin_crack",
        "Thin crack example (D00/D10 small width/height)",
        lambda r: r["status"] == "valid_positive"
        and any(
            b["class_code"] in ("D00", "D10")
            and min(b["bbox"][2] - b["bbox"][0], b["bbox"][3] - b["bbox"][1]) <= 25
            for b in r["target_boxes"]
        ),
    )
    _save_first_matching(
        "edge_touching",
        "Bounding box touching image edge",
        lambda r: r["status"] == "valid_positive" and r["edge_box_count"] > 0,
    )
    _save_first_matching(
        "validated_negative",
        "Verified negative (0 objects)",
        lambda r: r["status"] == "valid_negative",
    )
    _save_first_matching(
        "extra_label_mixed",
        "Mixed target + extra label (Repair/D44/etc.)",
        lambda r: r["status"] == "valid_positive" and len(r["extra_boxes"]) > 0,
    )
    _save_first_matching(
        "extra_only_excluded",
        "Excluded extra-only image",
        lambda r: r["status"] == "excluded" and r["exclude_reason"] == "extra_only_ambiguous",
    )
    _save_first_matching(
        "drone_sample",
        "China_Drone sample",
        lambda r: r["domain"] == "China_Drone" and r["status"] == "valid_positive",
    )
    _save_first_matching(
        "drone_repair_confounder",
        "China_Drone surface repair confounder",
        lambda r: r["domain"] == "China_Drone" and any(e["raw_label"] == "Repair" for e in r["extra_boxes"]),
    )

    issue_summary = dict(Counter(row["issue_type"] for row in all_issues))
    summary = {
        "total_paired_train_images": len(records),
        "total_unlabeled_test_images": int(sum(test_image_counts.values())),
        "total_valid_images": int(sum(v["valid_total_images"] for v in domain_stats.values())),
        "total_valid_positive_images": int(sum(v["valid_positive_images"] for v in domain_stats.values())),
        "total_valid_negative_images": int(sum(v["valid_negative_images"] for v in domain_stats.values())),
        "total_excluded_images": int(sum(v["excluded_images"] for v in domain_stats.values())),
        "total_valid_target_boxes": int(sum(v["total_valid_target_boxes"] for v in domain_stats.values())),
        "coordinate_convention": {
            "format": "Pascal VOC [xmin, ymin, xmax, ymax] in pixels",
            "starts_at_1_boxes_observed": int(sum(r["starts_at_1_count"] for r in records)),
            "edge_touching_boxes_observed": int(sum(r["edge_box_count"] for r in records)),
            "note": "Coordinates lie within [0, W] x [0, H] (many start at 1 from 1-indexed VOC tools); kept directly in pixel space and clipped to [0, W] x [0, H].",
        },
        "exact_duplicate_groups": [
            {"sha256": grp[0]["image_sha256"], "image_ids": [g["image_id"] for g in grp]}
            for grp in exact_dup_groups
        ],
        "near_duplicate_pair_count": len(near_dup_pairs),
        "near_duplicate_pairs_sample": near_dup_pairs[:50],
        "issue_counts": issue_summary,
        "cleaning_rules": cfg["data"]["cleaning_rules"],
        "domain_stats": domain_stats,
        "audit_overlays": overlay_manifest,
        "artifacts": {
            "issues_csv": to_relative_posix(issues_path),
            "audit_records_jsonl": to_relative_posix(records_path),
        },
    }

    audit_json_path = audit_dir / "audit.json"
    with audit_json_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"[audit] Done. Valid={summary['total_valid_images']} "
        f"(pos={summary['total_valid_positive_images']}, neg={summary['total_valid_negative_images']}), "
        f"Excluded={summary['total_excluded_images']}, Boxes={summary['total_valid_target_boxes']}"
    )
    return summary
