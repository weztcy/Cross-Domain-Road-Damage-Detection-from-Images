"""Stage 5: Model training (smoke test, baseline natural sampling, variant domain-uniform sampling)."""

from __future__ import annotations

import csv
import json
import logging
import math
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader, Sampler

from src.config import PROJECT_ROOT, resolve_path, set_seed, sha256_file, to_relative_posix
from src.dataset import RoadDamageDataset, detection_collate_fn, map_boxes_to_original
from src.metrics_utils import compute_coco_metrics, compute_operating_point_metrics
from src.models import build_detector, describe_preprocessing


class DomainUniformSampler(Sampler[int]):
    """Sample domains uniformly (1/K per domain), then sample uniformly within each domain."""

    def __init__(
        self,
        domains: list[str],
        num_samples: int,
        seed: int,
        epoch: int = 0,
    ) -> None:
        self.domains = domains
        self.num_samples = num_samples
        self.seed = seed
        self.epoch = epoch
        self.domain_indices: dict[str, list[int]] = defaultdict(list)
        for idx, dom in enumerate(domains):
            self.domain_indices[dom].append(idx)
        self.domain_names = sorted(self.domain_indices.keys())

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch * 1009)
        # Build per-domain shuffled cursors so every image in a domain is seen before repeating
        pools: dict[str, list[int]] = {}
        cursors: dict[str, int] = {}
        for dom in self.domain_names:
            idxs = list(self.domain_indices[dom])
            rng.shuffle(idxs)
            pools[dom] = idxs
            cursors[dom] = 0

        chosen_domains = rng.choice(self.domain_names, size=self.num_samples, replace=True)
        out: list[int] = []
        for dom in chosen_domains:
            c = cursors[dom]
            if c >= len(pools[dom]):
                idxs = list(self.domain_indices[dom])
                rng.shuffle(idxs)
                pools[dom] = idxs
                c = 0
            out.append(pools[dom][c])
            cursors[dom] = c + 1
        return iter(out)

    def __len__(self) -> int:
        return self.num_samples


def _setup_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger(f"train_{log_path.parent.name}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def _get_device(cfg: dict[str, Any]) -> torch.device:
    req = cfg["project"].get("device", "auto")
    if req == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(req)


def _evaluate_validation_epoch(
    model: torch.nn.Module,
    val_loader: DataLoader,
    val_records: list[dict[str, Any]],
    cfg: dict[str, Any],
    device: torch.device,
    use_amp: bool,
) -> dict[str, Any]:
    """Compute validation mAP50-95, AP50, macro F1@0.50 (conf=0.35), and val loss."""
    model.eval()
    pred_records: list[dict[str, Any]] = []
    with torch.no_grad():
        for images, targets in val_loader:
            gpu_imgs = [im.to(device, non_blocking=True) for im in images]
            with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
                outputs = model(gpu_imgs)
            for out, tgt in zip(outputs, targets):
                boxes_orig = map_boxes_to_original(
                    out["boxes"].detach().cpu(),
                    tgt["resized_size"],
                    tgt["orig_size"],
                )
                pred_records.append(
                    {
                        "image_id": tgt["image_id"],
                        "boxes": boxes_orig.tolist(),
                        "scores": out["scores"].detach().cpu().tolist(),
                        "labels": out["labels"].detach().cpu().tolist(),
                    }
                )

    class_map = cfg["data"]["target_classes"]
    coco_res = compute_coco_metrics(val_records, pred_records, class_map)
    op_res = compute_operating_point_metrics(
        val_records,
        pred_records,
        class_map,
        conf_thresh=0.35,
        nms_iou=float(cfg["model"].get("box_nms_thresh_model", 0.50)),
        match_iou=float(cfg["evaluation"]["operating_point_iou"]),
    )

    # Also compute validation loss in train() mode under no_grad()
    model.train()
    val_losses: list[float] = []
    with torch.no_grad():
        for images, targets in val_loader:
            gpu_imgs = [im.to(device, non_blocking=True) for im in images]
            gpu_tgts = [
                {
                    "boxes": t["boxes"].to(device, non_blocking=True),
                    "labels": t["labels"].to(device, non_blocking=True),
                }
                for t in targets
            ]
            with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
                loss_dict = model(gpu_imgs, gpu_tgts)
                total_loss = sum(loss_dict.values())
            if torch.isfinite(total_loss):
                val_losses.append(float(total_loss.item()))

    return {
        "val_loss": float(np.mean(val_losses)) if val_losses else float("nan"),
        "val_map": coco_res["map"],
        "val_map_50": coco_res["map_50"],
        "val_macro_f1_035": op_res["macro_f1"],
        "per_class_ap": coco_res["per_class"],
    }


def _run_smoke_test(
    cfg: dict[str, Any],
    exp_name: str,
    run_id: str,
    run_dir: Path,
    logger: logging.Logger,
    splits_sha: str,
) -> dict[str, Any]:
    """Verify train step, val forward, fresh checkpoint reload, tensor shapes, and overlay."""
    device = _get_device(cfg)
    exp_cfg = cfg["experiments"][exp_name]
    use_amp = bool(exp_cfg.get("amp", True)) and device.type == "cuda"
    prepared_dir = resolve_path(cfg["paths"]["prepared_dir"])

    train_ds = RoadDamageDataset(prepared_dir / "train.jsonl", cfg, is_train=True, max_samples=16)
    val_ds = RoadDamageDataset(prepared_dir / "val.jsonl", cfg, is_train=False, max_samples=8)

    train_loader = DataLoader(
        train_ds,
        batch_size=4,
        shuffle=True,
        num_workers=0,
        collate_fn=detection_collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=4,
        shuffle=False,
        num_workers=0,
        collate_fn=detection_collate_fn,
    )

    model = build_detector(cfg, load_pretrained=True).to(device)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(exp_cfg["lr"]),
        weight_decay=float(exp_cfg["weight_decay"]),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # 1. Optimizer updates
    model.train()
    step_losses: list[float] = []
    seen_label_ids: set[int] = set()
    tensor_shapes: list[list[int]] = []
    for step_idx, (images, targets) in enumerate(train_loader):
        if step_idx >= int(exp_cfg.get("smoke_test_steps", 2)):
            break
        for im, t in zip(images, targets):
            tensor_shapes.append(list(im.shape))
            seen_label_ids.update(t["labels"].tolist())
        gpu_imgs = [im.to(device) for im in images]
        gpu_tgts = [{"boxes": t["boxes"].to(device), "labels": t["labels"].to(device)} for t in targets]
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            loss_dict = model(gpu_imgs, gpu_tgts)
            loss = sum(loss_dict.values())
        assert torch.isfinite(loss), f"Non-finite smoke test loss: {loss}"
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        step_losses.append(float(loss.item()))

    # 2. Save checkpoint & reload from disk into a fresh model instance
    ckpt_path = run_dir / "last.pt"
    best_path = run_dir / "best.pt"
    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": 0,
        "experiment": exp_name,
        "run_id": run_id,
        "splits_csv_sha256": splits_sha,
        "config": cfg,
    }
    torch.save(payload, ckpt_path)
    torch.save(payload, best_path)

    # Fresh model load check
    fresh_model = build_detector(cfg, load_pretrained=False).to(device)
    loaded = torch.load(ckpt_path, map_location=device, weights_only=False)
    fresh_model.load_state_dict(loaded["model_state_dict"])
    fresh_model.eval()

    # 3. Validation forward & original-size overlay
    val_imgs, val_tgts = next(iter(val_loader))
    with torch.no_grad():
        with torch.amp.autocast("cuda", enabled=use_amp):
            outputs = fresh_model([im.to(device) for im in val_imgs])

    sample_out = outputs[0]
    sample_tgt = val_tgts[0]
    boxes_orig = map_boxes_to_original(
        sample_out["boxes"].detach().cpu(),
        sample_tgt["resized_size"],
        sample_tgt["orig_size"],
    )

    # Render overlay on original image
    rec0 = val_ds.records[0]
    orig_img_path = resolve_path(rec0["image_path"])
    overlay_path = run_dir / "smoke_overlay.png"
    with Image.open(orig_img_path).convert("RGB") as im:
        draw = ImageDraw.Draw(im)
        font = ImageFont.load_default()
        for gb in sample_tgt["orig_boxes"].tolist():
            draw.rectangle(gb, outline="#00E676", width=3)
        for pb, sc, lb in zip(
            boxes_orig.tolist()[:10],
            sample_out["scores"].detach().cpu().tolist()[:10],
            sample_out["labels"].detach().cpu().tolist()[:10],
        ):
            if sc >= 0.05:
                draw.rectangle(pb, outline="#FFAB00", width=2)
                draw.text((pb[0], max(0.0, pb[1] - 10)), f"c{lb}:{sc:.2f}", fill="#FFAB00", font=font)
        im.save(overlay_path)

    report = {
        "status": "passed",
        "device": str(device),
        "amp": use_amp,
        "optimizer_steps": len(step_losses),
        "train_losses": step_losses,
        "seen_label_ids": sorted(seen_label_ids),
        "sample_tensor_shapes": tensor_shapes[:4],
        "val_output_boxes_count": int(boxes_orig.shape[0]),
        "sample_image_id": sample_tgt["image_id"],
        "sample_orig_size": list(sample_tgt["orig_size"]),
        "sample_resized_size": list(sample_tgt["resized_size"]),
        "checkpoint_reloaded": True,
        "overlay_path": to_relative_posix(overlay_path),
        "splits_csv_sha256": splits_sha,
    }
    with (run_dir / "smoke_test_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    logger.info(f"Smoke test PASSED: losses={step_losses}, labels={sorted(seen_label_ids)}, overlay={report['overlay_path']}")
    return report


def run_train(
    cfg: dict[str, Any],
    experiment: str,
    run_id: str,
    smoke_test: bool = False,
    resume: bool = False,
) -> dict[str, Any]:
    """Execute Stage 5 training or smoke test."""
    if experiment not in cfg["experiments"]:
        raise ValueError(f"Unknown experiment '{experiment}'. Choose from {list(cfg['experiments'].keys())}")

    seed = int(cfg["project"]["seed"])
    set_seed(seed)

    audit_dir = resolve_path(cfg["paths"]["audit_dir"])
    splits_csv = audit_dir / "splits.csv"
    if not splits_csv.exists():
        raise FileNotFoundError("splits.csv missing. Run `prepare` before `train`.")
    splits_sha = sha256_file(splits_csv)

    runs_dir = resolve_path(cfg["paths"]["runs_dir"])
    run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = _setup_logger(run_dir / "train.log")

    # Save effective config with runtime metadata
    import torchvision
    import yaml

    device = _get_device(cfg)
    effective_cfg = {
        **cfg,
        "runtime": {
            "experiment": experiment,
            "run_id": run_id,
            "smoke_test": smoke_test,
            "resume": resume,
            "splits_csv_sha256": splits_sha,
            "torch_version": str(torch.__version__),
            "torchvision_version": str(torchvision.__version__),
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
            "preprocessing_spec": describe_preprocessing(cfg),
        },
    }
    with (run_dir / "effective_config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(effective_cfg, f, sort_keys=False)

    if smoke_test:
        return _run_smoke_test(cfg, experiment, run_id, run_dir, logger, splits_sha)

    exp_cfg = cfg["experiments"][experiment]
    use_amp = bool(exp_cfg.get("amp", True)) and device.type == "cuda"
    batch_size = int(exp_cfg["batch_size"])
    epochs = int(exp_cfg["epochs"])
    num_workers = int(cfg["project"].get("num_workers", 4))
    pin_memory = bool(cfg["project"].get("pin_memory", True)) and device.type == "cuda"

    prepared_dir = resolve_path(cfg["paths"]["prepared_dir"])
    train_ds = RoadDamageDataset(prepared_dir / "train.jsonl", cfg, is_train=True)
    val_ds = RoadDamageDataset(prepared_dir / "val.jsonl", cfg, is_train=False)

    val_records = [
        {
            "image_id": r["image_id"],
            "width": r["width"],
            "height": r["height"],
            "boxes": r["boxes"],
            "labels": r["labels"],
        }
        for r in val_ds.records
    ]

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        persistent_workers=(num_workers > 0),
        pin_memory=pin_memory,
        collate_fn=detection_collate_fn,
    )

    model = build_detector(cfg, load_pretrained=True).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        params,
        lr=float(exp_cfg["lr"]),
        weight_decay=float(exp_cfg["weight_decay"]),
    )

    max_steps = exp_cfg.get("max_steps_per_epoch")
    steps_per_epoch = math.ceil(len(train_ds) / batch_size)
    if max_steps is not None:
        steps_per_epoch = min(steps_per_epoch, int(max_steps))
    total_steps = epochs * steps_per_epoch

    warmup_steps = min(int(exp_cfg.get("warmup_steps", 250)), max(1, total_steps // 10))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch = 1
    best_map = -1.0
    history: list[dict[str, Any]] = []
    last_ckpt_path = run_dir / "last.pt"
    best_ckpt_path = run_dir / "best.pt"
    metrics_csv_path = run_dir / "metrics_per_epoch.csv"

    if resume and last_ckpt_path.exists():
        ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        if ckpt.get("splits_csv_sha256") != splits_sha:
            raise RuntimeError("Cannot resume: splits.csv SHA-256 mismatch!")
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_map = float(ckpt.get("best_map", -1.0))
        history = list(ckpt.get("history", []))
        logger.info(f"Resumed {run_id} from epoch {start_epoch - 1} (best_map={best_map:.4f})")

    sampling_strategy = exp_cfg["sampling_strategy"]
    train_domains = [r["domain"] for r in train_ds.records]
    unique_train_domains = sorted(set(train_domains))

    logger.info(
        f"Starting training run_id={run_id}, experiment={experiment}, strategy={sampling_strategy}, "
        f"train_n={len(train_ds)}, val_n={len(val_ds)}, epochs={epochs}, bs={batch_size}, "
        f"device={device}, amp={use_amp}, splits_sha={splits_sha[:12]}"
    )

    grad_clip = float(exp_cfg.get("grad_clip_norm", 10.0))

    for epoch in range(start_epoch, epochs + 1):
        t_ep0 = time.perf_counter()
        if sampling_strategy == "domain_uniform":
            ep_samples = len(train_ds) if max_steps is None else min(len(train_ds), int(max_steps) * batch_size)
            sampler = DomainUniformSampler(train_domains, num_samples=ep_samples, seed=seed, epoch=epoch)
            train_loader = DataLoader(
                train_ds,
                batch_size=batch_size,
                sampler=sampler,
                num_workers=num_workers,
                pin_memory=pin_memory,
                collate_fn=detection_collate_fn,
            )
        else:
            gen = torch.Generator()
            gen.manual_seed(seed + epoch)
            train_loader = DataLoader(
                train_ds,
                batch_size=batch_size,
                shuffle=True,
                generator=gen,
                num_workers=num_workers,
                pin_memory=pin_memory,
                collate_fn=detection_collate_fn,
            )

        model.train()
        running_losses: list[float] = []
        loss_comp_sums: Counter = Counter()
        domain_counts: Counter = Counter()
        steps_done = 0

        for step_idx, (images, targets) in enumerate(train_loader):
            if max_steps is not None and step_idx >= int(max_steps):
                break
            for t in targets:
                domain_counts[t["domain"]] += 1

            gpu_imgs = [im.to(device, non_blocking=True) for im in images]
            gpu_tgts = [
                {
                    "boxes": t["boxes"].to(device, non_blocking=True),
                    "labels": t["labels"].to(device, non_blocking=True),
                }
                for t in targets
            ]
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss_dict = model(gpu_imgs, gpu_tgts)
                loss = sum(loss_dict.values())

            if not torch.isfinite(loss):
                logger.warning(f"Epoch {epoch} step {step_idx}: non-finite loss={loss.item()}, skipping step")
                continue

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running_losses.append(float(loss.item()))
            for k, v in loss_dict.items():
                loss_comp_sums[k] += float(v.item())
            steps_done += 1

            if steps_done % 500 == 0 or steps_done == steps_per_epoch:
                logger.info(
                    f"Epoch {epoch}/{epochs} | step {steps_done}/{steps_per_epoch} | "
                    f"train_loss={np.mean(running_losses):.4f} | lr={optimizer.param_groups[0]['lr']:.6f}"
                )

        # Validation evaluation
        val_res = _evaluate_validation_epoch(model, val_loader, val_records, cfg, device, use_amp)
        epoch_sec = time.perf_counter() - t_ep0
        total_sampled = max(1, sum(domain_counts.values()))
        dom_props = {d: round(domain_counts.get(d, 0) / total_sampled, 4) for d in unique_train_domains}

        val_map = val_res["val_map"] if val_res["val_map"] is not None else 0.0
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(running_losses)) if running_losses else float("nan"),
            "train_loss_classifier": loss_comp_sums.get("loss_classifier", 0.0) / max(1, steps_done),
            "train_loss_box_reg": loss_comp_sums.get("loss_box_reg", 0.0) / max(1, steps_done),
            "train_loss_objectness": loss_comp_sums.get("loss_objectness", 0.0) / max(1, steps_done),
            "train_loss_rpn_box_reg": loss_comp_sums.get("loss_rpn_box_reg", 0.0) / max(1, steps_done),
            "val_loss": val_res["val_loss"],
            "val_map": val_map,
            "val_map_50": val_res["val_map_50"] if val_res["val_map_50"] is not None else 0.0,
            "val_macro_f1_035": val_res["val_macro_f1_035"] if val_res["val_macro_f1_035"] is not None else 0.0,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "steps": steps_done,
            "samples_seen": total_sampled,
            "epoch_seconds": round(epoch_sec, 2),
            "domain_proportions_json": json.dumps(dom_props),
        }
        history.append(row)

        logger.info(
            f"Epoch {epoch}/{epochs} DONE in {epoch_sec:.1f}s | "
            f"train_loss={row['train_loss']:.4f} | val_loss={row['val_loss']:.4f} | "
            f"val_mAP50-95={row['val_map']:.4f} | val_AP50={row['val_map_50']:.4f} | "
            f"val_F1@0.35={row['val_macro_f1_035']:.4f} | dom_props={dom_props}"
        )

        # Save CSV
        with metrics_csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)

        is_best = val_map > best_map
        if is_best:
            best_map = val_map

        ckpt_payload = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "epoch": epoch,
            "best_map": best_map,
            "history": history,
            "experiment": experiment,
            "run_id": run_id,
            "splits_csv_sha256": splits_sha,
            "config": cfg,
        }
        torch.save(ckpt_payload, last_ckpt_path)
        if is_best:
            torch.save(ckpt_payload, best_ckpt_path)
            logger.info(f"New BEST checkpoint saved at epoch {epoch} (val_mAP50-95={best_map:.4f})")

    summary = {
        "run_id": run_id,
        "experiment": experiment,
        "sampling_strategy": sampling_strategy,
        "epochs_completed": len(history),
        "best_val_map": best_map,
        "best_checkpoint": to_relative_posix(best_ckpt_path),
        "best_checkpoint_sha256": sha256_file(best_ckpt_path),
        "last_checkpoint": to_relative_posix(last_ckpt_path),
        "last_checkpoint_sha256": sha256_file(last_ckpt_path),
        "splits_csv_sha256": splits_sha,
        "history": history,
    }
    with (run_dir / "train_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary
