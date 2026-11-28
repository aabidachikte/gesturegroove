"""MediaPipe 21-landmark extraction and custom ML gesture classification."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np

from backend.config import BASE_DIR, GESTURE_TO_ACTION
from backend.gesture_state import GestureStabilizer
from backend.landmarks import (
    HAND_CONNECTIONS,
    SwipeTracker,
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


def heuristic_classify(points: np.ndarray) -> Tuple[str, float, Dict[str, float]]:
    """Lightweight geometric fallback classifier when no joblib model is trained yet.

    Expects raw or normalized (21, 3) landmarks. Returns (gesture, confidence, probs).
    """
    wrist = points[0]
    palm_scale = max(palm_size(points), 1e-4)

    # Finger extension ratios relative to wrist vs PIP joint
    index_ext = _dist(wrist, points[8]) > _dist(wrist, points[6]) * 1.12
    middle_ext = _dist(wrist, points[12]) > _dist(wrist, points[10]) * 1.12
    ring_ext = _dist(wrist, points[16]) > _dist(wrist, points[14]) * 1.12
    pinky_ext = _dist(wrist, points[20]) > _dist(wrist, points[18]) * 1.12

    thumb_tip_dist = _dist(points[4], points[5]) / palm_scale
    thumb_up = (points[4][1] < points[3][1] < points[2][1]) and thumb_tip_dist > 0.45
    pinch_dist = _dist(points[4], points[8]) / palm_scale

    # A pinch needs touching tips AND an otherwise open hand. Without the second
    # condition a relaxed fist or a stray frame was regularly misread as a pinch.
    fingers_open = middle_ext and ring_ext and pinky_ext
    if pinch_dist < 0.22 and fingers_open:
        gesture, conf = "pinch", 0.84
    elif index_ext and middle_ext and ring_ext and pinky_ext:
        gesture, conf = "open_palm", 0.86
    elif index_ext and middle_ext and not ring_ext and not pinky_ext:
        gesture, conf = "two_fingers", 0.85
    elif thumb_up and not index_ext and not middle_ext and not ring_ext and not pinky_ext:
        gesture, conf = "thumbs_up", 0.83
    else:
        gesture, conf = "neutral", 0.72

    probs = {
        "open_palm": 0.04,
        "thumbs_up": 0.04,
        "two_fingers": 0.04,
        "pinch": 0.04,
        "neutral": 0.04,
    }
    probs[gesture] = conf
    return gesture, conf, probs


class GestureClassifier:
    """Loads a trained scikit-learn pipeline and predicts gestures from 21 landmarks."""

    def __init__(
        self,
        model_path: Path,
        confidence_threshold: float = 0.70,
        swipe_threshold: float = 0.18,
        swipe_window_ms: int = 700,
        stable_frames: int = 5,
        release_frames: int = 3,
        hysteresis: float = 0.08,
        pinch_enter_ratio: float = 0.22,
        pinch_exit_ratio: float = 0.34,
        min_finger_straightness: float = 0.45,
    ) -> None:
        self.model_path = Path(model_path)
        self.confidence_threshold = confidence_threshold
        self.swipe_tracker = SwipeTracker(
            threshold=swipe_threshold,
            window_ms=swipe_window_ms,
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

        direction, delta_x = self.swipe_tracker.update_direction(
            wrist_x=float(points[0][0]),
            session_id=session_id,
            timestamp_ms=timestamp_ms,
        )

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
        swipe_detected = direction == "left" and gesture in ("open_palm", "neutral")
        stable = self.stabilizer.update(
            raw_gesture=gesture,
            confidence=confidence,
            points=points,
            session_id=session_id,
            swipe_detected=swipe_detected,
        )

        if swipe_detected:
            gesture = "swipe_left"
            confidence = max(confidence, min(0.98, 0.78 + abs(delta_x)))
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
                "delta_x": round(delta_x, 4),
                "probabilities": prob_map,
                **{k: v for k, v in stable.items() if k != "gesture"},
            },
        }


class HandLandmarkDetector:
    """MediaPipe Hands wrapper supporting both Tasks API (1.x) and legacy Solutions API."""

    def __init__(
        self,
        max_num_hands: int = 1,
        min_detection_confidence: float = 0.65,
        min_tracking_confidence: float = 0.60,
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
