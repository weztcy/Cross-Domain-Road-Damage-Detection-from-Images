"""TorchVision object detection model builders and preprocessing documentation."""

from __future__ import annotations

from typing import Any

import torch
from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
    FasterRCNN_ResNet50_FPN_V2_Weights,
    FCOS_ResNet50_FPN_Weights,
    RetinaNet_ResNet50_FPN_V2_Weights,
    fasterrcnn_mobilenet_v3_large_fpn,
    fasterrcnn_resnet50_fpn_v2,
    fcos_resnet50_fpn,
    retinanet_resnet50_fpn_v2,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor


def build_detector(cfg: dict[str, Any], load_pretrained: bool = True) -> torch.nn.Module:
    """Build a TorchVision detector configured for the 4 target road damage classes (+ background)."""
    model_cfg = cfg["model"]
    prep_cfg = cfg["preprocessing"]
    num_classes = len(cfg["data"]["target_classes"]) + 1  # 4 damage classes + background (0)

    arch = model_cfg["architecture"]
    min_size = int(prep_cfg["min_size"])
    max_size = int(prep_cfg["max_size"])
    trainable_layers = int(model_cfg.get("trainable_backbone_layers", 5))
    box_detections_per_img = int(model_cfg.get("box_detections_per_img", 100))
    box_score_thresh = float(model_cfg.get("box_score_thresh_eval", 0.05))
    box_nms_thresh = float(model_cfg.get("box_nms_thresh_model", 0.50))

    if arch == "fasterrcnn_mobilenet_v3_large_fpn":
        weights = FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT if load_pretrained else None
        model = fasterrcnn_mobilenet_v3_large_fpn(
            weights=weights,
            trainable_backbone_layers=trainable_layers if load_pretrained else 6,
            min_size=min_size,
            max_size=max_size,
            box_detections_per_img=box_detections_per_img,
            box_score_thresh=box_score_thresh,
            box_nms_thresh=box_nms_thresh,
        )
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
        return model

    if arch == "fasterrcnn_resnet50_fpn_v2":
        weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT if load_pretrained else None
        model = fasterrcnn_resnet50_fpn_v2(
            weights=weights,
            trainable_backbone_layers=trainable_layers if load_pretrained else 5,
            min_size=min_size,
            max_size=max_size,
            box_detections_per_img=box_detections_per_img,
            box_score_thresh=box_score_thresh,
            box_nms_thresh=box_nms_thresh,
        )
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
        return model

    if arch == "retinanet_resnet50_fpn_v2":
        weights = RetinaNet_ResNet50_FPN_V2_Weights.DEFAULT if load_pretrained else None
        return retinanet_resnet50_fpn_v2(
            weights=weights,
            num_classes=num_classes,
            weights_backbone=None,
            min_size=min_size,
            max_size=max_size,
        )

    if arch == "fcos_resnet50_fpn":
        weights = FCOS_ResNet50_FPN_Weights.DEFAULT if load_pretrained else None
        return fcos_resnet50_fpn(
            weights=weights,
            num_classes=num_classes,
            min_size=min_size,
            max_size=max_size,
        )

    raise ValueError(f"Unsupported architecture: {arch}")


def describe_preprocessing(cfg: dict[str, Any]) -> dict[str, Any]:
    """Return explicit preprocessing & coordinate inverse-mapping specification for protocol/docs."""
    prep = cfg["preprocessing"]
    return {
        "input_color_space": "RGB",
        "tensor_dtype": "torch.float32",
        "pixel_range_before_model_norm": "[0.0, 1.0]",
        "resize_strategy": "Aspect-ratio-preserving resize via TorchVision GeneralizedRCNNTransform",
        "min_size": int(prep["min_size"]),
        "max_size": int(prep["max_size"]),
        "batch_padding": "Zero-pad right/bottom to divisible-by-32 batch max dimensions (ImageList)",
        "normalization_mean": [0.485, 0.456, 0.406],
        "normalization_std": [0.229, 0.224, 0.225],
        "coordinate_inverse_mapping": (
            "GeneralizedRCNNTransform.postprocess scales predicted boxes from resized tensor "
            "coordinates back to original input image (H, W) pixels, clipped to [0, W] x [0, H]."
        ),
    }
