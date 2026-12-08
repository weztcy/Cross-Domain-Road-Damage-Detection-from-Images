"""Stage 3 & 4: Deterministic group-aware splitting, leakage checks, and prepared dataset export."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from src.audit import hamming_distance
from src.config import resolve_path, set_seed, sha256_file, to_relative_posix


class _DisjointSet:
    def __init__(self, items: list[str]) -> None:
        self.parent = {x: x for x in items}
        self.rank = {x: 0 for x in items}

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def _assign_domain_groups(
    groups: list[dict[str, Any]],
    ratios: tuple[float, float, float],
    rng: np.random.Generator,
) -> dict[str, str]:
    """Deterministically assign groups in one domain to (train, val, holdout_in_domain)
    targeting 80/10/10 image counts while preserving class balance."""
    total_imgs = sum(g["size"] for g in groups)
    target_counts = {
        "train": total_imgs * ratios[0],
        "val": total_imgs * ratios[1],
        "holdout_in_domain": total_imgs * ratios[2],
    }
    current_counts = {"train": 0, "val": 0, "holdout_in_domain": 0}
    split_class_counts: dict[str, Counter] = {
        "train": Counter(),
        "val": Counter(),
        "holdout_in_domain": Counter(),
    }

    # Shuffle deterministically first, then sort largest / rarest-class-containing groups first
    shuffled = list(groups)
    order = rng.permutation(len(shuffled))
    shuffled = [shuffled[i] for i in order]

    # Global class frequency in this domain to prioritize rare classes
    dom_class_freq = Counter()
    for g in shuffled:
        dom_class_freq.update(g["class_counts"])

    def _priority_key(g: dict[str, Any]) -> tuple[int, int]:
        # Higher rarity score first, then larger group size
        rarity = 0
        for cls_code, cnt in g["class_counts"].items():
            if cnt > 0 and dom_class_freq[cls_code] > 0:
                rarity += int(1_000_000 / dom_class_freq[cls_code])
        return (-rarity, -g["size"])

    shuffled.sort(key=_priority_key)

    split_names = ["train", "val", "holdout_in_domain"]
    assignments: dict[str, str] = {}
    for g in shuffled:
        # Score each split by normalized remaining deficit + rare class coverage bonus
        best_split = "train"
        best_score = -1e18
        for s in split_names:
            tgt = max(1.0, target_counts[s])
            deficit_ratio = (target_counts[s] - current_counts[s]) / tgt
            # Bonus if group brings a class currently absent or underrepresented in split s
            coverage_bonus = 0.0
            for cls_code, cnt in g["class_counts"].items():
                if cnt > 0 and split_class_counts[s][cls_code] == 0:
                    coverage_bonus += 0.35
            score = deficit_ratio + coverage_bonus
            if score > best_score:
                best_score = score
                best_split = s

        assignments[g["group_id"]] = best_split
        current_counts[best_split] += g["size"]
        split_class_counts[best_split].update(g["class_counts"])

    return assignments


def run_prepare(cfg: dict[str, Any]) -> dict[str, Any]:
    """Execute Stage 3 & 4 data preparation and verification."""
    seed = int(cfg["project"]["seed"])
    set_seed(seed)
    rng = np.random.default_rng(seed)

    audit_dir = resolve_path(cfg["paths"]["audit_dir"])
    prepared_dir = resolve_path(cfg["paths"]["prepared_dir"])
    prepared_dir.mkdir(parents=True, exist_ok=True)

    records_path = audit_dir / "audit_records.jsonl"
    if not records_path.exists():
        raise FileNotFoundError(
            f"Missing {records_path}. Run `python run.py audit --config configs/project.yaml` first."
        )

    all_records: list[dict[str, Any]] = []
    with records_path.open("r", encoding="utf-8") as f:
        for line in f:
            all_records.append(json.loads(line))

    valid_records = [r for r in all_records if r["status"] in ("valid_positive", "valid_negative")]
    excluded_records = [r for r in all_records if r["status"] == "excluded"]
    valid_records.sort(key=lambda r: r["image_id"])

    rec_by_id = {r["image_id"]: r for r in valid_records}
    dsu = _DisjointSet(list(rec_by_id.keys()))

    # 1. Exact SHA-256 duplicate grouping (across all domains)
    sha_to_ids: dict[str, list[str]] = defaultdict(list)
    for r in valid_records:
        sha_to_ids[r["image_sha256"]].append(r["image_id"])
    for ids in sha_to_ids.values():
        if len(ids) > 1:
            for other in ids[1:]:
                dsu.union(ids[0], other)

    # 2. Near-duplicate visual grouping within each domain (dHash Hamming <= threshold)
    near_thresh = int(cfg["splits"]["near_dup_hamming_threshold"])
    seq_gap = int(cfg["splits"]["sequence_gap_threshold"])
    by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in valid_records:
        by_dom[r["domain"]].append(r)

    for dom, dom_recs in by_dom.items():
        dom_recs.sort(key=lambda x: x["stem"])
        # Bucket by 16-bit prefix for fast exact/near match
        buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in dom_recs:
            if r["dhash"]:
                buckets[r["dhash"][:4]].append(r)
        for b_recs in buckets.values():
            if len(b_recs) > 1:
                for i in range(len(b_recs)):
                    hi = int(b_recs[i]["dhash"], 16)
                    for j in range(i + 1, len(b_recs)):
                        if hamming_distance(hi, int(b_recs[j]["dhash"], 16)) <= near_thresh:
                            dsu.union(b_recs[i]["image_id"], b_recs[j]["image_id"])

        # Also check immediate sequence window (up to seq_gap frames apart)
        for i in range(len(dom_recs)):
            if not dom_recs[i]["dhash"]:
                continue
            hi = int(dom_recs[i]["dhash"], 16)
            for j in range(i + 1, min(i + 1 + seq_gap, len(dom_recs))):
                if not dom_recs[j]["dhash"]:
                    continue
                if hamming_distance(hi, int(dom_recs[j]["dhash"], 16)) <= near_thresh:
                    dsu.union(dom_recs[i]["image_id"], dom_recs[j]["image_id"])

    # Build deterministic group IDs
    root_to_members: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in valid_records:
        root_to_members[dsu.find(r["image_id"])].append(r)

    # Assign stable group_id sorted by smallest member image_id
    holdout_cross_dom = cfg["data"]["holdout_cross_domain"]
    sorted_groups = sorted(root_to_members.values(), key=lambda m: min(x["image_id"] for x in m))

    group_objects: list[dict[str, Any]] = []
    cross_dom_dropped_ids: set[str] = set()
    for idx, members in enumerate(sorted_groups):
        members_sorted = sorted(members, key=lambda x: x["image_id"])
        domains_in_group = {m["domain"] for m in members_sorted}
        gid = f"grp_{idx:06d}"

        # If group touches locked holdout_cross_domain, preserve holdout_cross_domain and drop others
        if holdout_cross_dom in domains_in_group and len(domains_in_group) > 1:
            for m in members_sorted:
                if m["domain"] != holdout_cross_dom:
                    cross_dom_dropped_ids.add(m["image_id"])
            members_sorted = [m for m in members_sorted if m["domain"] == holdout_cross_dom]

        cls_counts = Counter()
        for m in members_sorted:
            for tb in m["target_boxes"]:
                cls_counts[tb["class_code"]] += 1

        group_objects.append(
            {
                "group_id": gid,
                "domains": sorted({m["domain"] for m in members_sorted}),
                "primary_domain": members_sorted[0]["domain"],
                "size": len(members_sorted),
                "members": members_sorted,
                "class_counts": cls_counts,
            }
        )

    # Assign splits: China_Drone -> holdout_drone; other 6 domains -> 80/10/10 per domain
    ratios = (
        float(cfg["splits"]["train_ratio"]),
        float(cfg["splits"]["val_ratio"]),
        float(cfg["splits"]["holdout_in_domain_ratio"]),
    )

    group_to_split: dict[str, str] = {}
    for g in group_objects:
        if g["primary_domain"] == holdout_cross_dom:
            group_to_split[g["group_id"]] = "holdout_drone"

    for dom in cfg["data"]["domains"]:
        if dom == holdout_cross_dom:
            continue
        dom_groups = [g for g in group_objects if g["primary_domain"] == dom]
        dom_assign = _assign_domain_groups(dom_groups, ratios, rng)
        group_to_split.update(dom_assign)

    # Build final split rows and prepared split JSONL files
    split_rows: list[dict[str, Any]] = []
    prepared_buckets: dict[str, list[dict[str, Any]]] = {
        "train": [],
        "val": [],
        "holdout_in_domain": [],
        "holdout_drone": [],
    }

    for g in group_objects:
        sp = group_to_split[g["group_id"]]
        for r in g["members"]:
            cls_counts = Counter(tb["class_code"] for tb in r["target_boxes"])
            row = {
                "image_id": r["image_id"],
                "domain": r["domain"],
                "split": sp,
                "group_id": g["group_id"],
                "image_path": r["image_path"],
                "xml_path": r["xml_path"],
                "image_sha256": r["image_sha256"],
                "width": r["width"],
                "height": r["height"],
                "num_valid_boxes": len(r["target_boxes"]),
                "num_D00": cls_counts.get("D00", 0),
                "num_D10": cls_counts.get("D10", 0),
                "num_D20": cls_counts.get("D20", 0),
                "num_D40": cls_counts.get("D40", 0),
                "num_extra_boxes": len(r["extra_boxes"]),
                "is_negative": int(len(r["target_boxes"]) == 0),
                "status": r["status"],
            }
            split_rows.append(row)

            prepared_buckets[sp].append(
                {
                    "image_id": r["image_id"],
                    "domain": r["domain"],
                    "split": sp,
                    "group_id": g["group_id"],
                    "image_path": r["image_path"],
                    "width": r["width"],
                    "height": r["height"],
                    "boxes": [tb["bbox"] for tb in r["target_boxes"]],
                    "labels": [tb["class_id"] for tb in r["target_boxes"]],
                    "class_codes": [tb["class_code"] for tb in r["target_boxes"]],
                    "extra_boxes": r["extra_boxes"],
                    "is_negative": len(r["target_boxes"]) == 0,
                }
            )

    split_rows.sort(key=lambda x: x["image_id"])

    # Write splits.csv
    splits_csv_path = audit_dir / "splits.csv"
    fieldnames = [
        "image_id",
        "domain",
        "split",
        "group_id",
        "image_path",
        "xml_path",
        "image_sha256",
        "width",
        "height",
        "num_valid_boxes",
        "num_D00",
        "num_D10",
        "num_D20",
        "num_D40",
        "num_extra_boxes",
        "is_negative",
        "status",
    ]
    with splits_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(split_rows)

    splits_sha256 = sha256_file(splits_csv_path)

    # Write prepared JSONL files
    prepared_paths: dict[str, str] = {}
    for sp, items in prepared_buckets.items():
        items.sort(key=lambda x: x["image_id"])
        out_p = prepared_dir / f"{sp}.jsonl"
        with out_p.open("w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item) + "\n")
        prepared_paths[sp] = to_relative_posix(out_p)

    # Cross-split leakage verification (exact SHA-256 and group_id overlap)
    sha_splits: dict[str, set[str]] = defaultdict(set)
    grp_splits: dict[str, set[str]] = defaultdict(set)
    seen_ids: set[str] = set()
    for row in split_rows:
        assert row["image_id"] not in seen_ids, f"Duplicate image_id in splits.csv: {row['image_id']}"
        seen_ids.add(row["image_id"])
        sha_splits[row["image_sha256"]].add(row["split"])
        grp_splits[row["group_id"]].add(row["split"])

    sha_leakages = [h for h, sps in sha_splits.items() if len(sps) > 1]
    grp_leakages = [g for g, sps in grp_splits.items() if len(sps) > 1]

    # Summarize split x domain x class stats
    split_summary: dict[str, Any] = {}
    for sp in ["train", "val", "holdout_in_domain", "holdout_drone"]:
        sp_rows = [r for r in split_rows if r["split"] == sp]
        dom_breakdown: dict[str, Any] = {}
        for dom in sorted({r["domain"] for r in sp_rows}):
            d_rows = [r for r in sp_rows if r["domain"] == dom]
            dom_breakdown[dom] = {
                "images": len(d_rows),
                "positives": sum(1 for r in d_rows if r["is_negative"] == 0),
                "negatives": sum(1 for r in d_rows if r["is_negative"] == 1),
                "boxes_total": sum(r["num_valid_boxes"] for r in d_rows),
                "D00": sum(r["num_D00"] for r in d_rows),
                "D10": sum(r["num_D10"] for r in d_rows),
                "D20": sum(r["num_D20"] for r in d_rows),
                "D40": sum(r["num_D40"] for r in d_rows),
            }
        split_summary[sp] = {
            "images": len(sp_rows),
            "positives": sum(1 for r in sp_rows if r["is_negative"] == 0),
            "negatives": sum(1 for r in sp_rows if r["is_negative"] == 1),
            "boxes_total": sum(r["num_valid_boxes"] for r in sp_rows),
            "D00": sum(r["num_D00"] for r in sp_rows),
            "D10": sum(r["num_D10"] for r in sp_rows),
            "D20": sum(r["num_D20"] for r in sp_rows),
            "D40": sum(r["num_D40"] for r in sp_rows),
            "domains": dom_breakdown,
        }

    # Verify reconciliation against raw inventory
    reconciliation = {
        "raw_paired_images": len(all_records),
        "valid_images_in_splits": len(split_rows),
        "excluded_images_from_audit": len(excluded_records),
        "dropped_cross_domain_holdout_leakage": len(cross_dom_dropped_ids),
        "reconciled_match": (
            len(split_rows) + len(excluded_records) + len(cross_dom_dropped_ids) == len(all_records)
        ),
    }

    summary = {
        "seed": seed,
        "splits_csv": to_relative_posix(splits_csv_path),
        "splits_csv_sha256": splits_sha256,
        "prepared_files": prepared_paths,
        "num_visual_groups": len(group_objects),
        "multi_image_groups": sum(1 for g in group_objects if g["size"] > 1),
        "max_group_size": max((g["size"] for g in group_objects), default=0),
        "leakage_checks": {
            "cross_split_exact_sha256_leaks": len(sha_leakages),
            "cross_split_group_id_leaks": len(grp_leakages),
            "passed": len(sha_leakages) == 0 and len(grp_leakages) == 0,
        },
        "reconciliation": reconciliation,
        "splits": split_summary,
    }

    summary_path = prepared_dir / "prepare_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"[prepare] Done. splits.csv SHA-256={splits_sha256[:12]}... | "
        f"train={split_summary['train']['images']}, val={split_summary['val']['images']}, "
        f"holdout_in_domain={split_summary['holdout_in_domain']['images']}, "
        f"holdout_drone={split_summary['holdout_drone']['images']} | "
        f"reconciled={reconciliation['reconciled_match']}"
    )
    return summary
