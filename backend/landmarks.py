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


# Landmark indices: thumb tip 4, index tip 8, middle MCP 9.
THUMB_TIP = 4
INDEX_TIP = 8
MIDDLE_MCP = 9
FINGER_CHAINS: Tuple[Tuple[int, int, int, int], ...] = (
    (5, 6, 7, 8),    # index
    (9, 10, 11, 12),  # middle
    (13, 14, 15, 16), # ring
    (17, 18, 19, 20), # pinky
)


def palm_size(points: np.ndarray) -> float:
    """Wrist-to-middle-knuckle distance, used as a scale-invariant hand ruler."""
    return max(float(np.linalg.norm(points[0] - points[MIDDLE_MCP])), 1e-6)


def finger_straightness(points: np.ndarray, chain: Tuple[int, int, int, int]) -> float:
    """Return 1.0 for a straight finger and <=0 for a sharply bent one."""
    mcp, pip, _dip, tip = chain
    first = points[pip] - points[mcp]
    second = points[tip] - points[pip]
    n1 = np.linalg.norm(first)
    n2 = np.linalg.norm(second)
    if n1 < 1e-8 or n2 < 1e-8:
        return 0.0
    return float(np.dot(first / n1, second / n2))


FINGER_EXTENDED_MIN = 0.55
FINGER_FOLDED_MAX = 0.20


def finger_states(points: np.ndarray) -> Tuple[List[str], List[float]]:
    """Classify each non-thumb finger as extended, folded, or partial.

    Straightness is a direction test (MCP→PIP vs PIP→tip), so it stays reliable
    even when a hand is tilted, whereas simple wrist-to-tip distances can call
    a relaxed or curled hand "open".
    """
    pts = np.asarray(points, dtype=np.float64).reshape(NUM_LANDMARKS, 3)
    straightness = [finger_straightness(pts, chain) for chain in FINGER_CHAINS]
    states: List[str] = []
    for value in straightness:
        if value >= FINGER_EXTENDED_MIN:
            states.append("extended")
        elif value <= FINGER_FOLDED_MAX:
            states.append("folded")
        else:
            states.append("partial")
    return states, straightness


def landmark_quality(points: np.ndarray) -> Dict[str, Any]:
    """Check whether landmarks describe a real, fully visible hand.

    MediaPipe occasionally returns a low-confidence hand from background noise.
    Those poses are too small or clipped to be trustworthy, so they are dropped
    before classification instead of being read as "open palm".
    """
    pts = np.asarray(points, dtype=np.float64).reshape(NUM_LANDMARKS, 3)
    xs, ys = pts[:, 0], pts[:, 1]
    scale = palm_size(pts)
    span = float(max(xs.max() - xs.min(), ys.max() - ys.min()))
    margin = 0.15
    inside = float(
        np.mean(
            (xs >= -margin)
            & (xs <= 1 + margin)
            & (ys >= -margin)
            & (ys <= 1 + margin)
        )
    )
    valid = scale >= 0.035 and span >= 0.09 and inside >= 0.80
    return {
        "palm_size": round(scale, 4),
        "span": round(span, 4),
        "inside_fraction": round(inside, 3),
        "valid": bool(valid),
    }


def pinch_metrics(points: np.ndarray) -> Dict[str, float]:
    """Compute the geometric evidence that the hand is making a real pinch.

    ``tip_ratio`` is the thumb-index tip distance divided by palm size.
    ``index_reach`` measures whether the index tip still points away from the
    wrist (pinch) or has curled back toward the palm (fist/relaxed hand). That
    distinction lets a natural pinch work even when the other fingers are relaxed.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(NUM_LANDMARKS, 3)
    scale = max(float(np.linalg.norm(pts[0, :2] - pts[MIDDLE_MCP, :2])), 1e-6)
    # Depth (z) is noisy between frames; pinch is a 2D contact gesture.
    tip_distance = float(np.linalg.norm(pts[THUMB_TIP, :2] - pts[INDEX_TIP, :2]))
    wrist_to_tip = float(np.linalg.norm(pts[0, :2] - pts[INDEX_TIP, :2]))
    wrist_to_mcp = max(float(np.linalg.norm(pts[0, :2] - pts[INDEX_TIP - 3, :2])), 1e-6)
    # For a true pinch the two tips are the closest contact. In a relaxed hand or
    # fist, the thumb usually rests against the index DIP/PIP instead, so the
    # thumb tip is closer to the index DIP than to the index tip.
    index_dip = float(np.linalg.norm(pts[THUMB_TIP, :2] - pts[INDEX_TIP - 1, :2]))
    thumb_ip = float(np.linalg.norm(pts[INDEX_TIP, :2] - pts[THUMB_TIP - 1, :2]))
    tips_are_contact = tip_distance <= 1.30 * min(index_dip, thumb_ip)
    straight = [finger_straightness(pts, chain) for chain in FINGER_CHAINS]
    return {
        "tip_distance": round(tip_distance, 6),
        "tip_ratio": round(tip_distance / scale, 6),
        "index_reach": round(wrist_to_tip / wrist_to_mcp, 4),
        "contact": float(tips_are_contact),
        "index_straightness": round(straight[0], 4),
        "other_straightness": round(float(np.mean(straight[1:])), 4),
    }


def is_true_pinch(
    points: np.ndarray,
    enter_ratio: float = 0.20,
    exit_ratio: float = 0.30,
    min_other_straightness: float = 0.30,
) -> Tuple[bool, Dict[str, float]]:
    """Validate pinch geometry with hysteresis.

    ``enter_ratio`` is strict when acquiring a pinch; ``exit_ratio`` is looser so
    normal hand jitter while holding a pinch does not drop the lock. The other
    fingers may be relaxed: ``index_reach`` (tip farther from the wrist than the
    knuckle) is what separates a pinch from a closed fist.
    """
    metrics = pinch_metrics(points)
    fingers_ok = (
        metrics["other_straightness"] >= min_other_straightness
        or metrics["tip_ratio"] <= enter_ratio
    )
    pointing = metrics["index_reach"] >= 0.95
    contact = metrics["contact"] >= 1.0
    # Both ratios are exposed so the stabiliser can apply hysteresis on release.
    metrics["enter_ratio"] = enter_ratio
    metrics["exit_ratio"] = exit_ratio
    metrics["fingers_ok"] = float(fingers_ok)
    metrics["pointing"] = float(pointing)
    return (
        fingers_ok and pointing and contact and metrics["tip_ratio"] <= enter_ratio,
        metrics,
    )


class SwipeTracker:
    """Detects horizontal swipe gestures across recent frames per session.

    Both directions are supported. Assumes mirrored webcam coordinates (a leftward
    user movement decreases x). Movement must be consistent, not just a large net
    delta caused by jitter or a slowly drifting hand.
    """

    def __init__(
        self,
        threshold: float = 0.13,
        window_ms: int = 900,
        cooldown_ms: int = 1000,
        min_step: float = 0.004,
        min_consistency: float = 0.70,
        min_samples: int = 3,
        min_span_ms: int = 120,
        max_step_ratio: float = 0.90,
    ) -> None:
        self.threshold = threshold
        self.window_ms = window_ms
        self.cooldown_ms = cooldown_ms
        self.min_step = min_step
        self.min_consistency = min_consistency
        self.min_samples = min_samples
        self.min_span_ms = min_span_ms
        self.max_step_ratio = max_step_ratio
        self._history: Dict[str, Deque[Tuple[int, float]]] = defaultdict(deque)
        self._last_trigger_ms: Dict[str, int] = {}

    def update_direction(
        self,
        wrist_x: float,
        session_id: str = "default",
        timestamp_ms: Optional[int] = None,
    ) -> Tuple[Optional[str], float]:
        """Record wrist x and return (direction ``left``/``right``/None, delta_x)."""
        now_ms = int(timestamp_ms if timestamp_ms is not None else time.time() * 1000)
        buf = self._history[session_id]

        if buf and now_ms < buf[-1][0]:
            buf.clear()

        buf.append((now_ms, float(wrist_x)))
        cutoff = now_ms - self.window_ms
        while buf and buf[0][0] < cutoff:
            buf.popleft()

        if len(buf) < self.min_samples or now_ms - buf[0][0] < self.min_span_ms:
            return None, 0.0

        delta_x = buf[-1][1] - buf[0][1]
        steps = [buf[i][1] - buf[i - 1][1] for i in range(1, len(buf))]
        # A single large jump is tracker jitter or a pose reset, not a swipe.
        if any(abs(step) > self.threshold * self.max_step_ratio for step in steps):
            return None, float(delta_x)
        moving = [step for step in steps if abs(step) >= self.min_step]
        if len(moving) < 2 or abs(delta_x) < self.threshold:
            return None, float(delta_x)

        direction = "left" if delta_x < 0 else "right"
        aligned = sum(abs(s) for s in moving if (s < 0) == (delta_x < 0))
        total = sum(abs(s) for s in moving)
        if total <= 0 or aligned / total < self.min_consistency:
            return None, float(delta_x)

        last_trigger = self._last_trigger_ms.get(session_id, -10**12)
        if now_ms - last_trigger < self.cooldown_ms:
            return None, float(delta_x)

        self._last_trigger_ms[session_id] = now_ms
        buf.clear()
        return direction, float(delta_x)

    def update(
        self,
        wrist_x: float,
        session_id: str = "default",
        timestamp_ms: Optional[int] = None,
    ) -> Tuple[bool, float]:
        """Backwards-compatible left-swipe API: (swipe_left_detected, delta_x)."""
        direction, delta_x = self.update_direction(wrist_x, session_id, timestamp_ms)
        return direction == "left", delta_x

    def recent_speed(self, session_id: str = "default") -> float:
        """Return the most recent frame-to-frame wrist movement."""
        buf = self._history.get(session_id)
        if not buf or len(buf) < 2:
            return 0.0
        return abs(buf[-1][1] - buf[-2][1])

    def reset(self, session_id: Optional[str] = None) -> None:
        """Clear tracked motion history for one or all sessions."""
        if session_id is None:
            self._history.clear()
            self._last_trigger_ms.clear()
        else:
            self._history.pop(session_id, None)
            self._last_trigger_ms.pop(session_id, None)
