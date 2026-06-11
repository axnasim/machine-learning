import torch
from torchvision.transforms import v2

# ImageNet statistics — standard for fine-tuning pretrained backbones
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Dataset native resolution
DEFAULT_SIZE = (640, 640)

# Build transforms for training and evaluation
def build_train_transforms(size: tuple[int, int] = DEFAULT_SIZE) -> v2.Compose:
    """Transforms for the training split — includes augmentation."""
    return v2.Compose([
        v2.Resize(size),
        v2.RandomHorizontalFlip(p=0.5),
        v2.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

# Build transforms for evaluation
def build_eval_transforms(size: tuple[int, int] = DEFAULT_SIZE) -> v2.Compose:
    """Transforms for validation / inference — deterministic, no augmentation."""
    return v2.Compose([
        v2.Resize(size),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
