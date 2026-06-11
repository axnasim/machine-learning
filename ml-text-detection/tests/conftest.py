import pytest
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "src" / "data"
ZIP_PATH = DATA_DIR / "raw" / "mixed.v1i.coco-segmentation.zip"


@pytest.fixture(scope="session")
def zip_path():
    assert ZIP_PATH.exists(), f"Dataset zip not found at {ZIP_PATH}"
    return ZIP_PATH


@pytest.fixture(scope="session")
def dataset(zip_path):
    from src.data.dataset_loader import COCOZipDataset
    return COCOZipDataset(zip_path=zip_path, split="train")
