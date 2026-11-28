"""Unit tests for 21-landmark normalization and swipe tracking."""

import numpy as np
import pytest

from backend.landmarks import SwipeTracker, normalize_landmarks


def _sample_landmarks() -> np.ndarray:
    rng = np.random.default_rng(7)
    return rng.uniform(0.2, 0.8, size=(21, 3))


def test_normalize_landmarks_translation_and_scale_invariant() -> None:
    base = _sample_landmarks()
    shifted_scaled = base * 2.5 + np.array([1.2, -0.4, 0.3])

    norm_a = normalize_landmarks(base)
    norm_b = normalize_landmarks(shifted_scaled)

    assert norm_a.shape == (63,)
    assert np.allclose(norm_a[:3], 0.0)
    assert np.allclose(norm_a, norm_b, atol=1e-6)


def test_normalize_landmarks_accepts_dicts_and_validates_count() -> None:
    pts = [{"x": 0.1 * i, "y": 0.05 * i, "z": 0.0} for i in range(21)]
    vec = normalize_landmarks(pts)
    assert vec.shape == (63,)

    with pytest.raises(ValueError, match="Expected 21 hand landmarks"):
        normalize_landmarks(pts[:10])


def test_swipe_tracker_detects_left_swipe_and_respects_cooldown() -> None:
    tracker = SwipeTracker(threshold=0.18, window_ms=700, cooldown_ms=1000)

    assert tracker.update(0.75, session_id="cam", timestamp_ms=1000)[0] is False
    assert tracker.update(0.65, session_id="cam", timestamp_ms=1100)[0] is False
    detected, delta = tracker.update(0.50, session_id="cam", timestamp_ms=1200)
    assert detected is True
    assert delta <= -0.18

    # Immediate follow-up frames inside cooldown should not re-trigger
    assert tracker.update(0.50, session_id="cam", timestamp_ms=1300)[0] is False
    assert tracker.update(0.40, session_id="cam", timestamp_ms=1400)[0] is False
    assert tracker.update(0.25, session_id="cam", timestamp_ms=1500)[0] is False
