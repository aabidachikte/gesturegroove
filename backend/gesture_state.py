"""Temporal gesture stabiliser.

A single noisy ML frame should never be able to fire a Spotify action. This module
turns raw per-frame predictions into a *lock*: a pose must stay consistent for a
number of frames, survive hysteresis, and then be released before it can fire
again. Holding a gesture therefore produces exactly one action.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np

from backend.landmarks import pinch_metrics


@dataclass
class SessionGestureState:
    candidate: str = "neutral"
    candidate_frames: int = 0
    locked: Optional[str] = None
    off_frames: int = 0


class GestureStabilizer:
    """Debounce + hysteresis + re-arm logic for gesture recognition."""

    def __init__(
        self,
        stable_frames: int = 5,
        release_frames: int = 3,
        confidence_threshold: float = 0.70,
        hysteresis: float = 0.08,
        pinch_enter_ratio: float = 0.20,
        pinch_exit_ratio: float = 0.30,
        min_finger_straightness: float = 0.30,
    ) -> None:
        self.stable_frames = max(2, int(stable_frames))
        self.release_frames = max(1, int(release_frames))
        self.confidence_threshold = float(confidence_threshold)
        self.hysteresis = max(0.0, float(hysteresis))
        self.pinch_enter_ratio = float(pinch_enter_ratio)
        self.pinch_exit_ratio = max(float(pinch_exit_ratio), self.pinch_enter_ratio)
        self.min_finger_straightness = float(min_finger_straightness)
        self._states: Dict[str, SessionGestureState] = {}

    def _state(self, session_id: str) -> SessionGestureState:
        if session_id not in self._states:
            self._states[session_id] = SessionGestureState()
        return self._states[session_id]

    def reset(self, session_id: Optional[str] = None) -> None:
        if session_id is None:
            self._states.clear()
        else:
            self._states.pop(session_id, None)

    def update(
        self,
        raw_gesture: str,
        confidence: float,
        points: np.ndarray,
        session_id: str = "default",
        swipe_detected: bool = False,
    ) -> Dict[str, Any]:
        """Consume one classified frame and return the stable gesture state.

        Returns a dict with ``gesture``, ``is_confident`` (True only on the rising
        edge), ``stable``, ``stability`` (0..1 progress toward a lock), and
        ``pinch`` diagnostics for the UI.
        """
        state = self._state(session_id)
        metrics = pinch_metrics(points)

        pinch_enter = self.pinch_enter_ratio
        pinch_exit = self.pinch_exit_ratio
        ratio_limit = pinch_exit if state.locked == "pinch" else pinch_enter
        # A firm pinch is valid even with relaxed neighbouring fingers. A looser
        # pinch still needs the other fingers reasonably straight so a fist does
        # not read as a pinch. Contact + a forward-pointing index keep this
        # reliable for natural, non-"OK sign" pinches.
        other_fingers_ok = (
            metrics["other_straightness"] >= self.min_finger_straightness
            or metrics["tip_ratio"] <= pinch_enter
        )
        pointing = metrics["index_reach"] >= 0.95
        contact = metrics["contact"] >= 1.0
        pinch_valid = (
            other_fingers_ok
            and pointing
            and contact
            and metrics["tip_ratio"] <= ratio_limit
        )

        # A classifier can say "pinch" for a relaxed or closed hand. Geometry wins.
        effective = raw_gesture
        rejected_pinches = 0
        if raw_gesture == "pinch" and not pinch_valid:
            effective = "neutral"
            rejected_pinches = 1

        # Hysteresis: keep an acquired gesture through small confidence dips,
        # but require the full threshold to acquire a new one.
        required = (
            max(0.45, self.confidence_threshold - self.hysteresis)
            if state.locked == raw_gesture
            else self.confidence_threshold
        )
        if float(confidence) < required:
            effective = "neutral"

        if effective != state.candidate:
            state.candidate = effective
            state.candidate_frames = 1
        else:
            state.candidate_frames += 1

        fired = False
        if state.locked is None:
            if (
                state.candidate != "neutral"
                and state.candidate_frames >= self.stable_frames
            ):
                state.locked = state.candidate
                fired = True
        elif state.candidate == state.locked:
            state.off_frames = 0
        else:
            state.off_frames += 1
            if state.off_frames >= self.release_frames:
                # Force a neutral beat so flipping poses cannot chain triggers.
                state.locked = None
                state.candidate = "neutral"
                state.candidate_frames = 0
                state.off_frames = 0

        # Swipes are motion events: immediate, but only once per motion and never
        # while a static pinch is locked. They also re-arm the static gesture lock.
        if swipe_detected and state.locked != "pinch":
            fired = True
            state.locked = None
            state.candidate = "neutral"
            state.candidate_frames = 0
            state.off_frames = 0

        locked = state.locked
        if locked is not None:
            display_gesture = locked
        elif state.candidate != "neutral":
            display_gesture = state.candidate
        else:
            display_gesture = (
                raw_gesture if state.candidate_frames < 2 and raw_gesture != "neutral"
                else "neutral"
            )

        if locked is not None:
            stability = 1.0
        elif state.candidate == "neutral":
            stability = 0.0
        else:
            stability = min(1.0, state.candidate_frames / self.stable_frames)
        return {
            "gesture": display_gesture,
            "raw_gesture": raw_gesture,
            "is_confident": fired,
            "trigger": fired,
            "stable": locked is not None,
            "stability": round(stability, 3),
            "frames_held": state.candidate_frames,
            "needs_release": locked is not None,
            "rejected_pinch": bool(rejected_pinches),
            "pinch": {
                "tip_ratio": metrics["tip_ratio"],
                "tip_distance": metrics["tip_distance"],
                "index_reach": metrics["index_reach"],
                "contact": bool(metrics["contact"]),
                "finger_straightness": metrics["other_straightness"],
                "valid": bool(pinch_valid),
                "enter_ratio": pinch_enter,
                "exit_ratio": pinch_exit,
            },
        }
