"""Real-time OpenCV + MediaPipe hand gesture recognizer connected to GestureGroove API."""

from __future__ import annotations

import argparse
import time

import cv2
import httpx

from backend.config import load_settings
from backend.ml.detector import GestureClassifier, HandLandmarkDetector


def run_realtime(api_url: str, camera_index: int = 0) -> None:
    """Capture webcam frames, classify gestures, and trigger /control on confident hits."""
    settings = load_settings()
    classifier = GestureClassifier(
        model_path=settings.model_path,
        confidence_threshold=settings.confidence_threshold,
        swipe_threshold=settings.swipe_threshold,
        swipe_window_ms=settings.swipe_window_ms,
        swipe_cooldown_ms=settings.swipe_cooldown_ms,
    )
    detector = HandLandmarkDetector()
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        detector.close()
        raise RuntimeError(f"Could not open webcam at index {camera_index}.")

    last_trigger_at = 0.0
    last_status = "Ready"

    print(f"GestureGroove OpenCV runner active (model={classifier.model_type}). Press 'q' to quit.")
    try:
        with httpx.Client(timeout=3.0) as client:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                frame = cv2.flip(frame, 1)
                landmarks, _ = detector.extract_from_bgr(frame, draw=True)

                label_text = "No hand detected"
                color = (160, 160, 160)

                if landmarks is not None:
                    result = classifier.predict(landmarks, session_id="opencv-local")
                    gesture = result["gesture"]
                    conf = result["confidence"]
                    meta = result["metadata"]
                    action = meta.get("action")
                    label_text = f"{gesture} ({conf:.2f}) -> {action or 'none'}"
                    color = (30, 215, 96) if meta["is_confident"] else (80, 200, 255)

                    now = time.monotonic()
                    if meta["is_confident"] and (now - last_trigger_at) >= settings.cooldown_seconds:
                        try:
                            resp = client.post(
                                f"{api_url.rstrip('/')}/control",
                                json={"gesture": gesture, "action": action},
                            )
                            if resp.status_code == 200:
                                payload = resp.json()
                                track = payload.get("current_track") or {}
                                track_name = track.get("name") or "No active track"
                                last_status = f"{payload.get('status')}: {action} ({track_name})"
                            else:
                                last_status = f"API {resp.status_code}"
                        except httpx.HTTPError as exc:
                            last_status = f"API offline ({exc})"
                        last_trigger_at = now

                cv2.putText(frame, label_text, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                cv2.putText(
                    frame,
                    f"Model: {classifier.model_type} | {last_status}",
                    (16, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (230, 230, 230),
                    1,
                )
                cv2.imshow("GestureGroove - Real-Time Control", frame)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        detector.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run standalone OpenCV gesture controller.")
    parser.add_argument("--api-url", default="http://127.0.0.1:8000", help="FastAPI server URL.")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index.")
    args = parser.parse_args()
    run_realtime(api_url=args.api_url, camera_index=args.camera)


if __name__ == "__main__":
    main()
