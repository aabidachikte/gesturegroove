"""21-point MediaPipe hand landmark parsing, normalization, and swipe tracking."""

from __future__ import annotations

import math
import time
from collections import defaultdict, deque
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

NUM_LANDMARKS = 21
NUM_FEATURES = NUM_LANDMARKS * 3

FEATURE_COLUMNS: List[str] = [
    f"lm_{idx}_{axis}"
    for idx in range(NUM_LANDMARKS)
    for axis in ("x", "y", "z")
]

HAND_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)


def _extract_point(item: Any, index: int) -> Tuple[float, float, float]:
    """Extract (x, y, z) floats from a dict, object, or sequence."""
    if isinstance(item, dict):
        if "x" not in item or "y" not in item:
            raise ValueError(f"Landmark {index} dict must include 'x' and 'y' keys.")
        x, y, z = item["x"], item["y"], item.get("z", 0.0)
    elif hasattr(item, "x") and hasattr(item, "y"):
        x, y, z = item.x, item.y, getattr(item, "z", 0.0)
    elif isinstance(item, (list, tuple, np.ndarray)):
        if len(item) < 2:
            raise ValueError(f"Landmark {index} sequence must have at least 2 values.")
        x, y = item[0], item[1]
        z = item[2] if len(item) >= 3 else 0.0
    else:
        raise ValueError(f"Unsupported landmark format at index {index}: {type(item)}")

    coords = (float(x), float(y), float(z))
    if not all(math.isfinite(v) for v in coords):
        raise ValueError(f"Landmark {index} contains non-finite coordinates.")
    return coords


def parse_landmarks(raw_landmarks: Sequence[Any]) -> np.ndarray:
    """Validate and convert 21 raw landmarks into a (21, 3) float64 array."""
    if len(raw_landmarks) != NUM_LANDMARKS:
        raise ValueError(
            f"Expected {NUM_LANDMARKS} hand landmarks, got {len(raw_landmarks)}."
        )
    points = [_extract_point(item, idx) for idx, item in enumerate(raw_landmarks)]
    return np.asarray(points, dtype=np.float64)


def normalize_landmarks(raw_landmarks: Sequence[Any]) -> np.ndarray:
    """Translate landmarks to the wrist (index 0) and scale by max Euclidean norm.

    Returns a 1D float64 vector of shape (63,) invariant to translation and scale.
    """
    points = (
        np.asarray(raw_landmarks, dtype=np.float64)
        if isinstance(raw_landmarks, np.ndarray) and raw_landmarks.shape == (NUM_LANDMARKS, 3)
        else parse_landmarks(raw_landmarks)
    )
    centered = points - points[0]
    norms = np.linalg.norm(centered, axis=1)
    max_norm = float(np.max(norms))
    if max_norm < 1e-8:
        return np.zeros(NUM_FEATURES, dtype=np.float64)
    normalized = centered / max_norm
    return normalized.reshape(-1)


class SwipeTracker:
    """Detects horizontal left-swipe gestures across recent frames per session.

    Assumes mirrored webcam coordinates (leftward user hand movement decreases x).
    """

    def __init__(
        self,
        threshold: float = 0.18,
        window_ms: int = 700,
        cooldown_ms: int = 1200,
    ) -> None:
        self.threshold = threshold
        self.window_ms = window_ms
        self.cooldown_ms = cooldown_ms
        self._history: Dict[str, Deque[Tuple[int, float]]] = defaultdict(deque)
        self._last_trigger_ms: Dict[str, int] = {}

    def update(
        self,
        wrist_x: float,
        session_id: str = "default",
        timestamp_ms: Optional[int] = None,
    ) -> Tuple[bool, float]:
        """Record wrist x position and return (swipe_left_detected, delta_x)."""
        now_ms = int(timestamp_ms if timestamp_ms is not None else time.time() * 1000)
        buf = self._history[session_id]

        # Reset stale or out-of-order history
        if buf and now_ms < buf[-1][0]:
            buf.clear()

        buf.append((now_ms, float(wrist_x)))
        cutoff = now_ms - self.window_ms
        while buf and buf[0][0] < cutoff:
            buf.popleft()

        if len(buf) < 3:
            return False, 0.0

        delta_x = buf[-1][1] - buf[0][1]
        last_trigger = self._last_trigger_ms.get(session_id, -10**12)
        if delta_x <= -self.threshold and (now_ms - last_trigger) >= self.cooldown_ms:
            self._last_trigger_ms[session_id] = now_ms
            buf.clear()
            return True, float(delta_x)

        return False, float(delta_x)

    def reset(self, session_id: Optional[str] = None) -> None:
        """Clear tracked motion history for one or all sessions."""
        if session_id is None:
            self._history.clear()
            self._last_trigger_ms.clear()
        else:
            self._history.pop(session_id, None)
            self._last_trigger_ms.pop(session_id, None)
