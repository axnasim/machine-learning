import json
import zipfile
from collections import defaultdict
from io import BytesIO
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

_DEFAULT_ZIP = Path(__file__).parent / "raw" / "mixed.v1i.coco-segmentation.zip"


class COCOZipDataset(Dataset):
    """PyTorch Dataset that reads images directly from the zipped COCO archive.

    Safe for use with DataLoader(num_workers > 0) because each worker opens
    its own ZipFile handle instead of sharing one across processes.
    """

    def __init__(self, zip_path=_DEFAULT_ZIP, split="train", transform=None):
        self.zip_path = Path(zip_path)
        self.split = split
        self.transform = transform

        with zipfile.ZipFile(self.zip_path) as zf:
            with zf.open(f"{split}/_annotations.coco.json") as f:
                coco = json.load(f)

        self.categories = {c["id"]: c["name"] for c in coco["categories"]}
        self.images = coco["images"]

        self._annots: dict[int, list] = defaultdict(list)
        for ann in coco["annotations"]:
            self._annots[ann["image_id"]].append(ann)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        meta = self.images[idx]

        with zipfile.ZipFile(self.zip_path) as zf:
            with zf.open(f"{self.split}/{meta['file_name']}") as f:
                image = Image.open(BytesIO(f.read())).convert("RGB")

        annots = self._annots[meta["id"]]

        boxes, labels, segmentations, areas, iscrowd = [], [], [], [], []
        for ann in annots:
            x, y, w, h = ann["bbox"]
            boxes.append([x, y, x + w, y + h])
            labels.append(ann["category_id"])
            segmentations.append(ann["segmentation"])
            areas.append(ann["area"])
            iscrowd.append(ann["iscrowd"])

        target = {
            "image_id": torch.tensor(meta["id"]),
            "boxes": torch.tensor(boxes, dtype=torch.float32)
            if boxes
            else torch.zeros((0, 4), dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.int64),
            "segmentations": segmentations,
            "area": torch.tensor(areas, dtype=torch.float32),
            "iscrowd": torch.tensor(iscrowd, dtype=torch.int64),
        }

        if self.transform is not None:
            image = self.transform(image)

        return image, target

    @property
    def num_classes(self) -> int:
        return len(self.categories)


def collate_fn(batch):
    """Custom collate that keeps targets as a list of dicts (required for
    detection models where each image has a variable number of boxes)."""
    images, targets = zip(*batch)
    return list(images), list(targets)


def build_dataloader(
    zip_path=_DEFAULT_ZIP,
    split="train",
    transform=None,
    batch_size: int = 8,
    num_workers: int = 4,
    shuffle: bool = True,
) -> DataLoader:
    dataset = COCOZipDataset(zip_path=zip_path, split=split, transform=transform)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )
