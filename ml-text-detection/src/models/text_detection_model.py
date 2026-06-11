from pathlib import Path

import torch
import torch.nn as nn
from torchvision.models.detection import (
    fasterrcnn_resnet50_fpn_v2,
    FasterRCNN_ResNet50_FPN_V2_Weights,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor


class TextDetectionModel(nn.Module):
    def __init__(self, num_classes: int, pretrained: bool = True):
        super().__init__()

        weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT if pretrained else None

        # image_mean/std are zeroed out because image_preprocessing.py already
        # applies ImageNet normalization — disabling it here avoids double-normalizing
        self.model = fasterrcnn_resnet50_fpn_v2(
            weights=weights,
            image_mean=[0.0, 0.0, 0.0],
            image_std=[1.0, 1.0, 1.0],
        )

        # Swap out the pretrained head for one sized to our class count
        # Some type checkers/versions expose cls_score as a Tensor stub without
        # the `in_features` attribute. Fall back to reading the weight shape
        # when `in_features` is not available.
        try:
            in_features = self.model.roi_heads.box_predictor.cls_score.in_features
        except Exception:
            in_features = self.model.roi_heads.box_predictor.cls_score.weight.shape[1]
        self.model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    def forward(self, images: list, targets: list | None = None):
        return self.model(images, targets)

    def save(self, path: str) -> None:
        torch.save(self.state_dict(), path)

    def load(self, path: str, device: str = "cpu") -> None:
        if not Path(path).exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        self.load_state_dict(torch.load(path, map_location=device))


def build_model(
    num_classes: int,
    pretrained: bool = True,
    device: str = "cpu",
) -> TextDetectionModel:
    model = TextDetectionModel(num_classes=num_classes, pretrained=pretrained)
    return model.to(device)
