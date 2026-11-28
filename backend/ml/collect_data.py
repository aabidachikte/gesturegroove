"""Collect labeled 21-landmark hand gesture samples into a CSV dataset."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List

import numpy as np

from backend.landmarks import FEATURE_COLUMNS, normalize_landmarks

KEY_TO_GESTURE: Dict[int, str] = {
    ord("1"): "open_palm",
    ord("2"): "thumbs_up",
    ord("3"): "two_fingers",
    ord("4"): "pinch",
    ord("5"): "neutral",
}


def _generate_synthetic_pose(gesture: str, rng: np.random.Generator) -> np.ndarray:
    """Create a realistic synthetic 21-landmark hand pose for smoke-testing ML."""
    pts = np.zeros((21, 3), dtype=np.float64)
    # Wrist at origin, base knuckles roughly in a fan
    pts[0] = [0.5, 0.8, 0.0]
    pts[1] = [0.44, 0.74, -0.01]
    pts[2] = [0.40, 0.67, -0.02]
    pts[3] = [0.38, 0.60, -0.02]
    pts[4] = [0.36, 0.54, -0.02]

    # MCPs for index, middle, ring, pinky
    mcps = [(0.45, 0.58), (0.50, 0.56), (0.55, 0.58), (0.60, 0.61)]
    for finger_idx, (mx, my) in enumerate(mcps):
        base = 5 + finger_idx * 4
        pts[base] = [mx, my, 0.0]
        # Default curled fingers
        pts[base + 1] = [mx, my - 0.05, -0.01]
        pts[base + 2] = [mx, my - 0.02, -0.02]
        pts[base + 3] = [mx, my + 0.02, -0.02]

    def extend_finger(finger_idx: int, length: float = 0.22) -> None:
        base = 5 + finger_idx * 4
        mx, my, _ = pts[base]
        pts[base + 1] = [mx, my - length * 0.35, 0.0]
        pts[base + 2] = [mx, my - length * 0.70, 0.0]
        pts[base + 3] = [mx, my - length, 0.0]

    if gesture == "open_palm":
        for i in range(4):
            extend_finger(i)
        pts[4] = [0.34, 0.52, 0.0]
    elif gesture == "two_fingers":
        extend_finger(0)
        extend_finger(1)
    elif gesture == "thumbs_up":
        pts[2] = [0.46, 0.62, 0.0]
        pts[3] = [0.46, 0.50, 0.0]
        pts[4] = [0.46, 0.38, 0.0]
    elif gesture == "pinch":
        pts[4] = [0.45, 0.44, 0.0]
        pts[6] = [0.45, 0.50, 0.0]
        pts[7] = [0.45, 0.46, 0.0]
        pts[8] = [0.455, 0.445, 0.0]
        extend_finger(1)
        extend_finger(2)
        extend_finger(3)

    # Apply random translation, scale, and Gaussian landmark jitter
    scale = rng.uniform(0.75, 1.35)
    shift = rng.uniform(-0.12, 0.12, size=(1, 3))
    jitter = rng.normal(0.0, 0.012, size=pts.shape)
    return pts * scale + shift + jitter


def write_synthetic_dataset(output_path: Path, samples_per_class: int = 80) -> int:
    """Generate a synthetic dataset for quick pipeline verification."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    classes = ["open_palm", "thumbs_up", "two_fingers", "pinch", "neutral"]

    rows: List[List[object]] = []
    for label in classes:
        for _ in range(samples_per_class):
            raw = _generate_synthetic_pose(label, rng)
            norm = normalize_landmarks(raw)
            rows.append([label, *[round(float(v), 6) for v in norm]])

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["label", *FEATURE_COLUMNS])
        writer.writerows(rows)

    print(f"Wrote {len(rows)} synthetic samples across {len(classes)} classes to {output_path}")
    return len(rows)


def collect_from_webcam(output_path: Path, camera_index: int = 0) -> None:
    """Open a live OpenCV webcam window to capture labeled 21-landmark samples."""
    import cv2

    from backend.ml.detector import HandLandmarkDetector

    output_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = output_path.exists() and output_path.stat().st_size > 0
    counts: Dict[str, int] = {g: 0 for g in KEY_TO_GESTURE.values()}

    detector = HandLandmarkDetector()
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        detector.close()
        raise RuntimeError(f"Could not open webcam at index {camera_index}.")

    print("Controls: press 1-5 while showing a hand gesture to record a sample. Press 'q' to quit.")
    try:
        with output_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["label", *FEATURE_COLUMNS])

            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                frame = cv2.flip(frame, 1)
                landmarks, handedness = detector.extract_from_bgr(frame, draw=True)

                y_offset = 28
                cv2.putText(
                    frame,
                    "Keys: 1=open_palm 2=thumbs_up 3=two_fingers 4=pinch 5=neutral | q=quit",
                    (12, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    (240, 240, 240),
                    1,
                )
                status = f"Hand: {handedness or 'None'} | Counts: {counts}"
                cv2.putText(
                    frame,
                    status,
                    (12, y_offset + 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (30, 215, 96) if landmarks else (120, 120, 240),
                    1,
                )

                cv2.imshow("GestureGroove - Dataset Collector", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key in KEY_TO_GESTURE and landmarks is not None:
                    label = KEY_TO_GESTURE[key]
                    norm = normalize_landmarks(landmarks)
                    writer.writerow([label, *[round(float(v), 6) for v in norm]])
                    f.flush()
                    counts[label] += 1
                    print(f"Saved {label} (session total: {counts[label]})")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        detector.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect GestureGroove landmark dataset.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/gestures.csv"),
        help="Destination CSV path.",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="OpenCV camera index.",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Generate synthetic pose samples instead of opening webcam.",
    )
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=80,
        help="Number of synthetic samples per class when --synthetic is set.",
    )
    args = parser.parse_args()

    if args.synthetic:
        write_synthetic_dataset(args.output, samples_per_class=args.samples_per_class)
    else:
        collect_from_webcam(args.output, camera_index=args.camera)


if __name__ == "__main__":
    main()
