from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image

from src.models.text_detection_model import TextDetectionModel, build_model
from src.utils.image_preprocessing import build_eval_transforms


@dataclass
class Detection:
    box: list[float]   # [x1, y1, x2, y2]
    label: int
    score: float
    category: str


class Predictor:
    """Bundles model, transforms, and threshold for repeated inference calls."""

    def __init__(
        self,
        model: TextDetectionModel,
        categories: dict[int, str],
        score_threshold: float = 0.5,
        device: str = "cpu",
    ):
        self.model = model.to(device).eval()
        self.categories = categories
        self.score_threshold = score_threshold
        self.device = device
        self._transform = build_eval_transforms()

    def predict(self, image: Image.Image | str | Path) -> list[Detection]:
        if not isinstance(image, Image.Image):
            path = Path(image)
            if not path.exists():
                raise FileNotFoundError(f"Image not found: {path}")
            image = Image.open(path).convert("RGB")

        tensor = self._transform(image).to(self.device)

        with torch.no_grad():
            outputs = self.model([tensor])

        return _parse_output(outputs[0], self.categories, self.score_threshold)

    def predict_batch(
        self, images: list[Image.Image | str | Path]
    ) -> list[list[Detection]]:
        tensors = []
        for img in images:
            if not isinstance(img, Image.Image):
                img = Image.open(img).convert("RGB")
            tensors.append(self._transform(img).to(self.device))

        with torch.no_grad():
            outputs = self.model(tensors)

        return [_parse_output(o, self.categories, self.score_threshold) for o in outputs]


def _parse_output(
    output: dict,
    categories: dict[int, str],
    threshold: float,
) -> list[Detection]:
    boxes = output["boxes"].cpu()
    labels = output["labels"].cpu()
    scores = output["scores"].cpu()

    keep = scores >= threshold
    detections = []
    for box, label, score in zip(boxes[keep], labels[keep], scores[keep]):
        label_id = label.item()
        detections.append(Detection(
            box=box.tolist(),
            label=label_id,
            score=round(score.item(), 4),
            category=categories.get(label_id, "unknown"),
        ))
    return detections


def load_predictor(
    checkpoint_path: str | Path,
    categories: dict[int, str],
    num_classes: int,
    score_threshold: float = 0.5,
    device: str = "cpu",
) -> Predictor:
    if not Path(checkpoint_path).exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    model = build_model(num_classes=num_classes, pretrained=False, device=device)
    model.load(str(checkpoint_path), device=device)
    return Predictor(
        model=model,
        categories=categories,
        score_threshold=score_threshold,
        device=device,
    )
