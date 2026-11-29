"""Tests for strict pose geometry, hand-quality gating, and swipe display priority."""

from pathlib import Path

import numpy as np

from backend.landmarks import landmark_quality
from backend.ml.detector import GestureClassifier, heuristic_classify
from backend.ml.collect_data import _generate_synthetic_pose


def _pose(gesture: str) -> np.ndarray:
    return _generate_synthetic_pose(gesture, np.random.default_rng(5))


def test_heuristic_keeps_pinch_and_thumbs_up_distinct() -> None:
    assert heuristic_classify(_pose("pinch"))[0] == "pinch"
    assert heuristic_classify(_pose("thumbs_up"))[0] == "thumbs_up"
    assert heuristic_classify(_pose("open_palm"))[0] == "open_palm"
    assert heuristic_classify(_pose("two_fingers"))[0] == "two_fingers"


def test_tracker_jitter_is_never_read_as_a_trigger_pose() -> None:
    rng = np.random.default_rng(17)
    neutral = _generate_synthetic_pose("neutral", rng)
    for _ in range(100):
        jittered = neutral + rng.normal(0, 0.02, neutral.shape)
        gesture, confidence, _ = heuristic_classify(jittered)
        assert gesture == "neutral"
        assert confidence < 0.70


def test_low_quality_or_clipped_hands_are_rejected() -> None:
    tiny = _pose("open_palm") * 0.05
    assert landmark_quality(tiny)["valid"] is False

    clipped = _pose("open_palm").copy()
    clipped[:, 1] += 1.2
    assert landmark_quality(clipped)["valid"] is False

    assert landmark_quality(_pose("open_palm"))["valid"] is True


def test_swipe_holds_display_and_blocks_open_palm_relock(tmp_path: Path) -> None:
    classifier = GestureClassifier(tmp_path / "missing.joblib", stable_frames=3)
    base = _pose("open_palm")
    last = None
    for i in range(5):
        moving = base.copy()
        moving[:, 0] -= 0.05 * i
        last = classifier.predict(moving, session_id="swipe", timestamp_ms=1000 + i * 120)
    assert last is not None
    assert last["gesture"] == "swipe_left"
    assert last["metadata"]["is_confident"] is True

    for i in range(3):
        after = classifier.predict(base, session_id="swipe", timestamp_ms=1700 + i * 120)
        assert after["gesture"] == "swipe_left"
        assert after["metadata"]["swipe_hold"] is True
        assert after["metadata"]["is_confident"] is False
