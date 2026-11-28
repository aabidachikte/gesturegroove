"""Tests for stable gesture locking and strict pinch geometry."""

import numpy as np

from backend.gesture_state import GestureStabilizer
from backend.landmarks import is_true_pinch
from backend.ml.collect_data import _generate_synthetic_pose


def _pose(gesture: str) -> np.ndarray:
    return _generate_synthetic_pose(gesture, np.random.default_rng(3))


def test_gesture_fires_once_after_stable_frames_and_requires_release() -> None:
    stab = GestureStabilizer(stable_frames=4, release_frames=2)
    palm = _pose("open_palm")

    results = [
        stab.update("open_palm", 0.9, palm, session_id="cam") for _ in range(8)
    ]
    assert [r["is_confident"] for r in results] == [False, False, False, True, False, False, False, False]
    assert results[-1]["stable"] is True
    assert results[-1]["needs_release"] is True

    # Switching pose cannot immediately fire: a neutral beat must pass first.
    two = _pose("two_fingers")
    switched = [stab.update("two_fingers", 0.9, two, session_id="cam") for _ in range(6)]
    assert not any(r["is_confident"] for r in switched[:2])
    assert switched[-1]["is_confident"] is True


def test_low_confidence_frames_never_lock() -> None:
    stab = GestureStabilizer(stable_frames=3)
    palm = _pose("open_palm")
    for _ in range(10):
        result = stab.update("open_palm", 0.55, palm, session_id="noisy")
    assert result["is_confident"] is False
    assert result["stable"] is False
    assert result["stability"] < 1.0


def test_pinch_geometry_rejects_relaxed_hand_and_accepts_true_pinch() -> None:
    pinch_pose = _pose("pinch")
    valid, metrics = is_true_pinch(pinch_pose, enter_ratio=0.22)
    assert valid is True
    assert metrics["tip_ratio"] < 0.22
    assert metrics["fingers_ok"] == 1.0

    for gesture in ("neutral", "open_palm", "two_fingers", "thumbs_up"):
        valid, _ = is_true_pinch(_pose(gesture), enter_ratio=0.22)
        assert valid is False, f"{gesture} was mistakenly accepted as a pinch"


def test_false_pinch_prediction_is_suppressed() -> None:
    stab = GestureStabilizer(stable_frames=2)
    neutral = _pose("neutral")

    for _ in range(6):
        result = stab.update("pinch", 0.95, neutral, session_id="false-pinch")
    assert result["rejected_pinch"] is True
    assert result["is_confident"] is False
    assert result["stable"] is False
    assert result["pinch"]["valid"] is False


def test_swipe_overrides_lock_and_is_a_single_trigger() -> None:
    stab = GestureStabilizer(stable_frames=2)
    palm = _pose("open_palm")
    for _ in range(4):
        stab.update("open_palm", 0.9, palm, session_id="swipe-cam")

    result = stab.update("open_palm", 0.9, palm, session_id="swipe-cam", swipe_detected=True)
    assert result["is_confident"] is True
    assert result["stable"] is False
    assert result["needs_release"] is False
