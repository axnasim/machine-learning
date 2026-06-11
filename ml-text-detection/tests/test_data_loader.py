import torch
from torch.utils.data import DataLoader

from src.data.dataset_loader import COCOZipDataset, build_dataloader, collate_fn


def test_dataset_length(dataset):
    assert len(dataset) == 612


def test_dataset_num_classes(dataset):
    assert dataset.num_classes == 79


def test_getitem_returns_image_and_target(dataset):
    image, target = dataset[0]
    assert image is not None
    assert isinstance(target, dict)


def test_image_is_pil(dataset):
    from PIL import Image
    image, _ = dataset[0]
    assert isinstance(image, Image.Image)


def test_target_keys(dataset):
    _, target = dataset[0]
    assert "image_id" in target
    assert "boxes" in target
    assert "labels" in target
    assert "segmentations" in target
    assert "area" in target
    assert "iscrowd" in target


def test_boxes_shape_and_dtype(dataset):
    _, target = dataset[0]
    boxes = target["boxes"]
    assert isinstance(boxes, torch.Tensor)
    assert boxes.dtype == torch.float32
    assert boxes.ndim == 2
    assert boxes.shape[1] == 4


def test_boxes_are_xyxy(dataset):
    _, target = dataset[0]
    boxes = target["boxes"]
    if boxes.shape[0] > 0:
        assert (boxes[:, 2] >= boxes[:, 0]).all(), "x2 should be >= x1"
        assert (boxes[:, 3] >= boxes[:, 1]).all(), "y2 should be >= y1"


def test_labels_dtype(dataset):
    _, target = dataset[0]
    assert target["labels"].dtype == torch.int64


def test_image_id_matches_dataset_order(dataset):
    _, target = dataset[0]
    assert target["image_id"].item() == dataset.images[0]["id"]


def test_empty_annotation_image_has_zero_boxes(dataset):
    for i in range(len(dataset)):
        image, target = dataset[i]
        if target["labels"].numel() == 0:
            assert target["boxes"].shape == (0, 4)
            break


def test_transform_applied(zip_path):
    from src.utils.image_preprocessing import build_eval_transforms
    ds = COCOZipDataset(zip_path=zip_path, transform=build_eval_transforms())
    image, _ = ds[0]
    assert isinstance(image, torch.Tensor)
    assert image.shape == (3, 640, 640)
    assert image.dtype == torch.float32


def test_build_dataloader_returns_dataloader(zip_path):
    loader = build_dataloader(zip_path=zip_path, batch_size=2, num_workers=0, shuffle=False)
    assert isinstance(loader, DataLoader)


def test_dataloader_batch_structure(zip_path):
    loader = build_dataloader(zip_path=zip_path, batch_size=2, num_workers=0, shuffle=False)
    images, targets = next(iter(loader))
    assert len(images) == 2
    assert len(targets) == 2
    assert isinstance(targets[0], dict)
