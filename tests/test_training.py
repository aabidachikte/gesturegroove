"""Tests for synthetic dataset generation and scikit-learn model training."""

from pathlib import Path

import numpy as np

from backend.ml.collect_data import _generate_synthetic_pose, write_synthetic_dataset
from backend.ml.detector import GestureClassifier
from backend.ml.train_model import train_and_save


def test_train_and_load_classifier(tmp_path: Path) -> None:
    csv_path = tmp_path / "gestures.csv"
    model_path = tmp_path / "gesture_classifier.joblib"

    count = write_synthetic_dataset(csv_path, samples_per_class=40)
    assert count == 200

    summary = train_and_save(
        data_path=csv_path,
        output_path=model_path,
        model_choice="best",
    )
    assert summary["accuracy"] >= 0.90
    assert model_path.exists()

    clf = GestureClassifier(model_path=model_path, confidence_threshold=0.70)
    assert clf.using_trained_model is True

    rng = np.random.default_rng(123)
    pose = _generate_synthetic_pose("two_fingers", rng)
    pred = clf.predict(pose, session_id="test-train", timestamp_ms=1000)
    assert pred["gesture"] == "two_fingers"
    assert pred["confidence"] >= 0.70
    assert pred["metadata"]["action"] == "next_track"
