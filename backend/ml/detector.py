"""MediaPipe 21-landmark extraction and custom ML gesture classification."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np

from backend.config import BASE_DIR, GESTURE_TO_ACTION
from backend.gesture_state import GestureStabilizer
from backend.landmarks import (
    HAND_CONNECTIONS,
    SwipeTracker,
    finger_states,
    landmark_quality,
    normalize_landmarks,
    parse_landmarks,
    palm_size,
)

HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
DEFAULT_TASK_MODEL_PATH = BASE_DIR / "models" / "hand_landmarker.task"


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a[:2] - b[:2]))


def pose_diagnostics(points: np.ndarray, pinch_enter_ratio: float = 0.20) -> Dict[str, Any]:
    """Expose the raw geometry behind a prediction for tuning and UI feedback."""
    states, straightness = finger_states(points)
    scale = max(palm_size(points), 1e-4)
    xy = np.asarray(points, dtype=np.float64)[:, :2]
    thumb_raised = bool(
        points[4][1] < points[5][1] - 0.50 * scale
        and _dist(points[4], points[5]) / scale > 0.42
        and _dist(points[4], points[8]) / scale > 0.55
    )
    return {
        "finger_states": states,
        "finger_straightness": [round(float(v), 3) for v in straightness],
        "thumb_raised": thumb_raised,
        "pinch_ratio": round(_dist(points[4], points[8]) / scale, 4),
        "pinch_index_reach": round(
            float(np.linalg.norm(xy[0] - xy[8]))
            / max(float(np.linalg.norm(xy[0] - xy[5])), 1e-6),
            4,
        ),
        "pinch_contact": bool(
            _dist(points[4], points[8])
            <= 1.30 * min(_dist(points[4], points[7]), _dist(points[8], points[3]))
        ),
        "pinch_limit": pinch_enter_ratio,
        "hand_quality": landmark_quality(points),
    }


def heuristic_classify(points: np.ndarray) -> Tuple[str, float, Dict[str, float]]:
    """Classify a hand from explicit finger states, not loose distance ratios.

    The four non-thumb fingers are measured by joint straightness. A pinch only
    needs the thumb and index tips to touch while the index still points away
    from the palm; the remaining fingers are free to relax. That keeps pinch
    reachable for a natural hand while still separating it from a fist and a
    thumbs-up (where the thumb is far from the index tip).
    """
    stats = pose_diagnostics(points)
    states = stats["finger_states"]
    extended = [state == "extended" for state in states]
    folded = [state == "folded" for state in states]
    any_partial = any(state == "partial" for state in states)
    thumb_raised = stats["thumb_raised"]
    pinch_ok = (
        stats["pinch_ratio"] <= 0.20
        and stats["pinch_index_reach"] >= 0.95
        and stats["pinch_contact"]
    )

    # Order matters: touching thumb/index tips with a forward-pointing index is
    # a pinch regardless of how the other fingers are curled.
    if pinch_ok:
        gesture, conf = "pinch", 0.88
    elif thumb_raised and all(folded):
        gesture, conf = "thumbs_up", 0.87
    elif extended[0] and extended[1] and folded[2] and folded[3] and not any_partial:
        gesture, conf = "two_fingers", 0.86
    elif all(extended) and not any_partial:
        gesture, conf = "open_palm", 0.90
    else:
        gesture, conf = "neutral", 0.55

    probs = {
        "open_palm": 0.03,
        "thumbs_up": 0.03,
        "two_fingers": 0.03,
        "pinch": 0.03,
        "neutral": 0.03,
    }
    probs[gesture] = conf
    return gesture, conf, probs


class GestureClassifier:
    """Loads a trained scikit-learn pipeline and predicts gestures from 21 landmarks."""

    def __init__(
        self,
        model_path: Path,
        confidence_threshold: float = 0.70,
        swipe_threshold: float = 0.13,
        swipe_window_ms: int = 900,
        swipe_cooldown_ms: int = 1000,
        stable_frames: int = 5,
        release_frames: int = 3,
        hysteresis: float = 0.08,
        pinch_enter_ratio: float = 0.20,
        pinch_exit_ratio: float = 0.30,
        min_finger_straightness: float = 0.30,
    ) -> None:
        self.model_path = Path(model_path)
        self.confidence_threshold = confidence_threshold
        self.swipe_tracker = SwipeTracker(
            threshold=swipe_threshold,
            window_ms=swipe_window_ms,
            cooldown_ms=swipe_cooldown_ms,
        )
        self.stabilizer = GestureStabilizer(
            stable_frames=stable_frames,
            release_frames=release_frames,
            confidence_threshold=confidence_threshold,
            hysteresis=hysteresis,
            pinch_enter_ratio=pinch_enter_ratio,
            pinch_exit_ratio=pinch_exit_ratio,
            min_finger_straightness=min_finger_straightness,
        )
        self.pipeline: Any = None
        self.classes: List[str] = []
        self.model_type: str = "heuristic_fallback"
        self.metrics: Dict[str, Any] = {}
        self._swipe_hold_until: Dict[str, int] = {}
        self.load()

    def load(self) -> bool:
        """Load trained model bundle if it exists on disk."""
        if not self.model_path.exists():
            self.pipeline = None
            self.classes = []
            self.model_type = "heuristic_fallback"
            self.metrics = {}
            return False

        bundle = joblib.load(self.model_path)
        if isinstance(bundle, dict) and "pipeline" in bundle:
            self.pipeline = bundle["pipeline"]
            self.classes = [str(c) for c in bundle.get("classes", [])]
            self.model_type = str(
                bundle.get("model_type", type(self.pipeline[-1]).__name__)
            )
            self.metrics = dict(bundle.get("metrics", {}))
        else:
            self.pipeline = bundle
            self.classes = [str(c) for c in getattr(bundle, "classes_", [])]
            self.model_type = type(bundle).__name__
            self.metrics = {}
        return True

    @property
    def using_trained_model(self) -> bool:
        """Return True when a trained joblib model is loaded."""
        return self.pipeline is not None

    def predict(
        self,
        raw_landmarks: Sequence[Any],
        session_id: str = "default",
        timestamp_ms: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Classify 21 landmarks, then require a stable pose before exposing a trigger."""
        points = parse_landmarks(raw_landmarks)
        features = normalize_landmarks(points).reshape(1, -1)
        now_ms = int(timestamp_ms if timestamp_ms is not None else time.time() * 1000)

        direction, delta_x = self.swipe_tracker.update_direction(
            wrist_x=float(points[0][0]),
            session_id=session_id,
            timestamp_ms=timestamp_ms,
        )
        hand_speed = self.swipe_tracker.recent_speed(session_id)
        moving = hand_speed >= 0.014
        swipe_hold_active = now_ms < self._swipe_hold_until.get(session_id, 0)

        if self.pipeline is not None:
            if hasattr(self.pipeline, "predict_proba"):
                probas = self.pipeline.predict_proba(features)[0]
                classes = [str(c) for c in self.pipeline.classes_]
                prob_map = {cls: round(float(p), 4) for cls, p in zip(classes, probas)}
                best_idx = int(np.argmax(probas))
                gesture = classes[best_idx]
                confidence = float(probas[best_idx])
            else:
                gesture = str(self.pipeline.predict(features)[0])
                confidence = 0.85
                prob_map = {gesture: confidence}
        else:
            gesture, confidence, prob_map = heuristic_classify(points)

        # A swipe must be an intentional motion, not a pinch being dragged around.
        swipe_detected = direction == "left" and gesture not in ("pinch", "thumbs_up")
        if swipe_detected or swipe_hold_active:
            self._swipe_hold_until[session_id] = now_ms + 900

        # Static poses cannot lock while the hand is moving or just after a swipe.
        # This stops an open palm from flickering back during a left swipe.
        raw_for_lock = (
            "neutral"
            if (swipe_detected or swipe_hold_active or moving)
            else gesture
        )
        stable = self.stabilizer.update(
            raw_gesture=raw_for_lock,
            confidence=confidence,
            points=points,
            session_id=session_id,
            swipe_detected=swipe_detected,
        )

        if swipe_detected or swipe_hold_active:
            gesture = "swipe_left"
            confidence = max(confidence, min(0.98, 0.82 + abs(delta_x)))
            prob_map["swipe_left"] = round(confidence, 4)
        else:
            gesture = stable["gesture"]

        action = GESTURE_TO_ACTION.get(gesture)
        is_confident = bool(stable["is_confident"]) and action is not None

        return {
            "gesture": gesture,
            "confidence": round(confidence, 4),
            "metadata": {
                "model_type": self.model_type,
                "using_trained_model": self.using_trained_model,
                "action": action,
                "is_confident": is_confident,
                "confidence_threshold": self.confidence_threshold,
                "swipe_detected": swipe_detected,
                "swipe_hold": swipe_hold_active and not swipe_detected,
                "delta_x": round(delta_x, 4),
                "hand_speed": round(hand_speed, 4),
                "moving": moving,
                "pose": pose_diagnostics(points, self.stabilizer.pinch_enter_ratio),
                "probabilities": prob_map,
                **{k: v for k, v in stable.items() if k != "gesture"},
            },
        }


class HandLandmarkDetector:
    """MediaPipe Hands wrapper supporting both Tasks API (1.x) and legacy Solutions API."""

    def __init__(
        self,
        max_num_hands: int = 1,
        min_detection_confidence: float = 0.75,
        min_tracking_confidence: float = 0.70,
        task_model_path: Optional[Path] = None,
    ) -> None:
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise RuntimeError(
                "MediaPipe is not installed. Run `pip install -r requirements.txt`."
            ) from exc

        self._mp = mp
        self._mode = ""
        self._hands: Any = None
        self._landmarker: Any = None

        if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            self._mode = "solutions"
            self._hands = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=max_num_hands,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            return

        if hasattr(mp, "tasks"):
            from mediapipe.tasks.python.core import base_options as mp_base
            from mediapipe.tasks.python.vision import RunningMode, hand_landmarker

            model_file = Path(task_model_path or DEFAULT_TASK_MODEL_PATH)
            self._ensure_task_model(model_file)

            options = hand_landmarker.HandLandmarkerOptions(
                base_options=mp_base.BaseOptions(model_asset_path=str(model_file)),
                running_mode=RunningMode.IMAGE,
                num_hands=max_num_hands,
                min_hand_detection_confidence=min_detection_confidence,
                min_hand_presence_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            self._mode = "tasks"
            self._landmarker = hand_landmarker.HandLandmarker.create_from_options(options)
            return

        raise RuntimeError("Installed MediaPipe build does not expose solutions or tasks API.")

    @staticmethod
    def _ensure_task_model(model_file: Path) -> None:
        if model_file.exists() and model_file.stat().st_size > 0:
            return
        import httpx

        model_file.parent.mkdir(parents=True, exist_ok=True)
        with httpx.Client(timeout=30.0, follow_redirects=True) as client:
            resp = client.get(HAND_LANDMARKER_URL)
            resp.raise_for_status()
            model_file.write_bytes(resp.content)

    @staticmethod
    def _draw_landmarks(
        frame_bgr: np.ndarray, landmarks: List[Dict[str, float]]
    ) -> None:
        import cv2

        h, w = frame_bgr.shape[:2]
        pts = [(int(lm["x"] * w), int(lm["y"] * h)) for lm in landmarks]
        for start_idx, end_idx in HAND_CONNECTIONS:
            cv2.line(frame_bgr, pts[start_idx], pts[end_idx], (29, 185, 84), 2)
        for px, py in pts:
            cv2.circle(frame_bgr, (px, py), 4, (245, 248, 252), -1)

    def extract_from_bgr(
        self, frame_bgr: np.ndarray, draw: bool = False
    ) -> Tuple[Optional[List[Dict[str, float]]], Optional[str]]:
        """Extract 21 landmarks from a BGR image frame.

        Returns (landmarks_list_or_None, handedness_label_or_None).
        """
        import cv2

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        raw_landmarks: Any = None
        handedness: Optional[str] = None

        if self._mode == "solutions":
            rgb.flags.writeable = False
            results = self._hands.process(rgb)
            if not results.multi_hand_landmarks:
                return None, None
            raw_landmarks = results.multi_hand_landmarks[0].landmark
            if results.multi_handedness:
                handedness = results.multi_handedness[0].classification[0].label
        else:
            mp_image = self._mp.Image(
                image_format=self._mp.ImageFormat.SRGB,
                data=np.ascontiguousarray(rgb),
            )
            results = self._landmarker.detect(mp_image)
            if not results.hand_landmarks:
                return None, None
            raw_landmarks = results.hand_landmarks[0]
            if results.handedness and results.handedness[0]:
                handedness = results.handedness[0][0].category_name

        landmarks = [
            {
                "x": round(float(lm.x), 6),
                "y": round(float(lm.y), 6),
                "z": round(float(lm.z), 6),
            }
            for lm in raw_landmarks
        ]

        if draw:
            self._draw_landmarks(frame_bgr, landmarks)

        return landmarks, handedness

    def close(self) -> None:
        """Release MediaPipe graph resources."""
        if self._hands is not None:
            self._hands.close()
            self._hands = None
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
