"""PyTorch Dataset, TorchVision transforms.v2 pipelines, and coordinate inverse-mapping."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import tv_tensors
from torchvision.transforms import v2

from src.config import resolve_path


def build_transforms(cfg: dict[str, Any], is_train: bool) -> v2.Compose:
    """Build TorchVision transforms.v2 pipeline for training or deterministic evaluation/inference."""
    prep = cfg["preprocessing"]
    min_size = int(prep["min_size"])
    max_size = int(prep["max_size"])

    ops: list[Any] = [
        v2.ToImage(),
        v2.Resize(size=min_size, max_size=max_size, antialias=True),
    ]
    if is_train:
        aug = prep["train_augmentations"]
        flip_p = float(aug.get("horizontal_flip_prob", 0.5))
        if flip_p > 0:
            ops.append(v2.RandomHorizontalFlip(p=flip_p))
        cj = aug.get("color_jitter")
        if cj:
            ops.append(
                v2.ColorJitter(
                    brightness=float(cj.get("brightness", 0.0)),
                    contrast=float(cj.get("contrast", 0.0)),
                    saturation=float(cj.get("saturation", 0.0)),
                    hue=float(cj.get("hue", 0.0)),
                )
            )
    ops.append(v2.SanitizeBoundingBoxes(min_size=1.0))
    ops.append(v2.ToDtype(torch.float32, scale=True))
    return v2.Compose(ops)


def build_inference_transform(cfg: dict[str, Any]) -> v2.Compose:
    """Deterministic image-only preprocessing matching validation/holdout."""
    prep = cfg["preprocessing"]
    min_size = int(prep["min_size"])
    max_size = int(prep["max_size"])
    return v2.Compose(
        [
            v2.ToImage(),
            v2.Resize(size=min_size, max_size=max_size, antialias=True),
            v2.ToDtype(torch.float32, scale=True),
        ]
    )


def map_boxes_to_original(
    boxes: torch.Tensor,
    resized_hw: tuple[int, int],
    orig_hw: tuple[int, int],
) -> torch.Tensor:
    """Map XYXY boxes from resized tensor space back to original (H, W) pixel coordinates."""
    if boxes.numel() == 0:
        return boxes.clone()
    res_h, res_w = resized_hw
    orig_h, orig_w = orig_hw
    scale_x = float(orig_w) / float(res_w)
    scale_y = float(orig_h) / float(res_h)
    mapped = boxes.clone()
    mapped[:, 0] = (mapped[:, 0] * scale_x).clamp(0.0, float(orig_w))
    mapped[:, 2] = (mapped[:, 2] * scale_x).clamp(0.0, float(orig_w))
    mapped[:, 1] = (mapped[:, 1] * scale_y).clamp(0.0, float(orig_h))
    mapped[:, 3] = (mapped[:, 3] * scale_y).clamp(0.0, float(orig_h))
    return mapped


class RoadDamageDataset(Dataset):
    """Dataset reading prepared JSONL records and applying TorchVision transforms.v2."""

    def __init__(
        self,
        jsonl_path: str | Path,
        cfg: dict[str, Any],
        is_train: bool = False,
        max_samples: int | None = None,
    ) -> None:
        self.jsonl_path = Path(jsonl_path)
        self.cfg = cfg
        self.is_train = is_train
        self.transforms = build_transforms(cfg, is_train=is_train)

        self.records: list[dict[str, Any]] = []
        with self.jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                self.records.append(json.loads(line))
                if max_samples is not None and len(self.records) >= max_samples:
                    break

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, dict[str, Any]]:
        rec = self.records[idx]
        img_path = resolve_path(rec["image_path"])
        with Image.open(img_path) as im:
            orig_w, orig_h = im.size
            if max(orig_w, orig_h) > 1600 and getattr(im, "format", "") == "JPEG":
                im.draft("RGB", (1600, 1600))
            im_rgb = im.convert("RGB")
            dw, dh = im_rgb.size

            boxes_list = rec["boxes"]
            labels_list = rec["labels"]
            if len(boxes_list) > 0:
                orig_boxes_t = torch.tensor(boxes_list, dtype=torch.float32)
                labels_t = torch.tensor(labels_list, dtype=torch.int64)
                if (dw, dh) != (orig_w, orig_h):
                    scale_vec = torch.tensor(
                        [dw / orig_w, dh / orig_h, dw / orig_w, dh / orig_h],
                        dtype=torch.float32,
                    )
                    boxes_t = orig_boxes_t * scale_vec
                else:
                    boxes_t = orig_boxes_t
            else:
                orig_boxes_t = torch.zeros((0, 4), dtype=torch.float32)
                boxes_t = orig_boxes_t
                labels_t = torch.zeros((0,), dtype=torch.int64)

            target_in = {
                "boxes": tv_tensors.BoundingBoxes(
                    boxes_t,
                    format="XYXY",
                    canvas_size=(dh, dw),
                ),
                "labels": labels_t,
            }
            img_t, target_out = self.transforms(im_rgb, target_in)

        res_h, res_w = int(img_t.shape[-2]), int(img_t.shape[-1])
        target_final: dict[str, Any] = {
            "boxes": target_out["boxes"].as_subclass(torch.Tensor),
            "labels": target_out["labels"],
            "image_id": rec["image_id"],
            "domain": rec["domain"],
            "orig_size": (orig_h, orig_w),
            "resized_size": (res_h, res_w),
            "orig_boxes": orig_boxes_t,
            "orig_labels": labels_t,
        }
        return img_t, target_final


def detection_collate_fn(
    batch: list[tuple[torch.Tensor, dict[str, Any]]],
) -> tuple[list[torch.Tensor], list[dict[str, Any]]]:
    """Collate function returning lists of tensors and target dicts for TorchVision detectors."""
    images = [item[0] for item in batch]
    targets = [item[1] for item in batch]
    return images, targets
