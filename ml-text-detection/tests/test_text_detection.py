import torch
import pytest
from PIL import Image
import numpy as np

from src.models.text_detection_model import TextDetectionModel, build_model
from src.inference.inference import Detection, Predictor, _parse_output

NUM_CLASSES = 80  # 79 dataset categories + 1 background


@pytest.fixture(scope="module")
def model():
    return build_model(num_classes=NUM_CLASSES, pretrained=False)


@pytest.fixture(scope="module")
def categories(dataset):
    return dataset.categories


@pytest.fixture(scope="module")
def predictor(model, categories):
    return Predictor(model=model, categories=categories, score_threshold=0.3)


@pytest.fixture
def fake_image():
    arr = np.random.randint(0, 255, (640, 640, 3), dtype="uint8")
    return Image.fromarray(arr)


# --- Model ---

def test_build_model_returns_correct_type():
    m = build_model(num_classes=NUM_CLASSES, pretrained=False)
    assert isinstance(m, TextDetectionModel)


def test_model_head_num_classes():
    m = build_model(num_classes=NUM_CLASSES, pretrained=False)
    out_features = m.model.roi_heads.box_predictor.cls_score.out_features
    assert out_features == NUM_CLASSES


def test_model_eval_forward(model):
    model.eval()
    imgs = [torch.rand(3, 640, 640)]
    with torch.no_grad():
        out = model(imgs)
    assert isinstance(out, list)
    assert "boxes" in out[0]
    assert "labels" in out[0]
    assert "scores" in out[0]


def test_model_train_forward_returns_losses(model):
    model.train()
    imgs = [torch.rand(3, 640, 640)]
    targets = [{
        "boxes": torch.tensor([[10.0, 20.0, 100.0, 200.0]]),
        "labels": torch.tensor([1], dtype=torch.int64),
    }]
    losses = model(imgs, targets)
    assert isinstance(losses, dict)
    assert all(v.item() >= 0 for v in losses.values())
    model.eval()


def test_model_save_and_load(tmp_path, model):
    path = tmp_path / "model.pth"
    model.save(str(path))
    assert path.exists()

    loaded = build_model(num_classes=NUM_CLASSES, pretrained=False)
    loaded.load(str(path))

    for (_, p1), (_, p2) in zip(model.state_dict().items(), loaded.state_dict().items()):
        assert torch.equal(p1, p2)


# --- Predictor ---

def test_predictor_predict_returns_list(predictor, fake_image):
    detections = predictor.predict(fake_image)
    assert isinstance(detections, list)


def test_predictor_detections_are_detection_type(predictor, fake_image):
    detections = predictor.predict(fake_image)
    for d in detections:
        assert isinstance(d, Detection)


def test_predictor_box_format(predictor, fake_image):
    detections = predictor.predict(fake_image)
    for d in detections:
        x1, y1, x2, y2 = d.box
        assert x2 >= x1
        assert y2 >= y1


def test_predictor_scores_above_threshold(predictor, fake_image):
    detections = predictor.predict(fake_image)
    for d in detections:
        assert d.score >= predictor.score_threshold


def test_predictor_batch_length(predictor, fake_image):
    results = predictor.predict_batch([fake_image, fake_image])
    assert len(results) == 2


# --- _parse_output ---

def test_parse_output_threshold_filtering():
    output = {
        "boxes": torch.tensor([[0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 20.0, 20.0]]),
        "labels": torch.tensor([1, 2]),
        "scores": torch.tensor([0.9, 0.2]),
    }
    cats = {1: "book", 2: "laptop"}
    detections = _parse_output(output, cats, threshold=0.5)
    assert len(detections) == 1
    assert detections[0].category == "book"


def test_parse_output_unknown_category():
    output = {
        "boxes": torch.tensor([[0.0, 0.0, 10.0, 10.0]]),
        "labels": torch.tensor([99]),
        "scores": torch.tensor([0.8]),
    }
    detections = _parse_output(output, categories={}, threshold=0.5)
    assert detections[0].category == "unknown"


def test_parse_output_empty_when_all_below_threshold():
    output = {
        "boxes": torch.tensor([[0.0, 0.0, 10.0, 10.0]]),
        "labels": torch.tensor([1]),
        "scores": torch.tensor([0.1]),
    }
    detections = _parse_output(output, {1: "book"}, threshold=0.5)
    assert detections == []
