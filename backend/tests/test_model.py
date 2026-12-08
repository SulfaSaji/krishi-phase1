"""Runs the real disease_classifier_v1/model.onnx. Needs onnxruntime. Run with: pytest"""
from pathlib import Path

import pytest

pytest.importorskip("onnxruntime")

from app.config import Settings  # noqa: E402
from app.services.classifier import Classifier  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
SAMPLES = {  # photos in the repo root -> expected class
    "blast.jpeg": "blast",
    "bacterial_leaf_blight.jpg.jpeg": "bacterial_leaf_blight",
    "dead heart.jfif": "dead_heart",
}


@pytest.fixture(scope="module")
def clf():
    s = Settings()
    if not s.onnx_path.exists():
        pytest.skip(f"{s.onnx_path} not present")
    return Classifier.load(s)


def test_real_model_loads_with_training_settings(clf):
    assert clf.runtime == "onnx" and clf.spec.input_shape == (1, 3, 384, 384)
    assert 0.5 < clf.temperature < 0.7


@pytest.mark.parametrize("name,expected", SAMPLES.items())
def test_real_model_on_sample_photos(clf, name, expected):
    path = REPO / name
    if not path.exists():
        pytest.skip(f"{name} not present")
    r = clf.predict(path.read_bytes())
    assert r["label"] == expected and r["confidence_level"] == "high"
