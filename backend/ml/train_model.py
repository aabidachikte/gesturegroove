"""Train and evaluate Random Forest, SVM, and MLP gesture classifiers."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def load_dataset(csv_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load normalized landmark features and labels from a CSV file."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    features: List[List[float]] = []
    labels: List[str] = []

    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if not header or header[0] != "label":
            raise ValueError("CSV must start with 'label' column followed by 63 features.")

        for row_num, row in enumerate(reader, start=2):
            if not row:
                continue
            if len(row) != 64:
                raise ValueError(f"Row {row_num} expected 64 columns, got {len(row)}.")
            labels.append(row[0].strip())
            features.append([float(val) for val in row[1:]])

    if len(labels) < 10:
        raise ValueError("Need at least 10 samples to train a classifier.")

    return np.asarray(features, dtype=np.float64), np.asarray(labels)


def build_candidate_pipelines(random_state: int = 42) -> Dict[str, Pipeline]:
    """Create candidate scikit-learn pipelines for Random Forest, SVM, and MLP."""
    return {
        "rf": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=200,
                        max_depth=16,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "svm": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    SVC(
                        kernel="rbf",
                        C=5.0,
                        gamma="scale",
                        probability=True,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "mlp": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    MLPClassifier(
                        hidden_layer_sizes=(128, 64),
                        max_iter=400,
                        early_stopping=False,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }


def train_and_save(
    data_path: Path,
    output_path: Path,
    model_choice: str = "best",
    test_size: float = 0.2,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Train selected model(s), evaluate accuracy, and save the winning bundle."""
    X, y = load_dataset(data_path)
    unique_classes = sorted(set(y.tolist()))
    if len(unique_classes) < 2:
        raise ValueError("Dataset must contain at least 2 distinct gesture classes.")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    candidates = build_candidate_pipelines(random_state=random_state)
    if model_choice != "best":
        if model_choice not in candidates:
            raise ValueError(f"Unsupported model choice '{model_choice}'.")
        candidates = {model_choice: candidates[model_choice]}

    results: Dict[str, Dict[str, Any]] = {}
    best_name = ""
    best_acc = -1.0
    best_pipeline = None
    best_report = ""

    for name, pipeline in candidates.items():
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)
        acc = float(accuracy_score(y_test, preds))
        report = classification_report(y_test, preds, zero_division=0)
        results[name] = {
            "accuracy": round(acc, 4),
            "estimator": type(pipeline[-1]).__name__,
        }
        print(f"\n=== {name.upper()} ({type(pipeline[-1]).__name__}) | Accuracy: {acc:.4f} ===")
        print(report)

        if acc > best_acc:
            best_acc = acc
            best_name = name
            best_pipeline = pipeline
            best_report = report

    assert best_pipeline is not None
    output_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "pipeline": best_pipeline,
        "classes": [str(c) for c in best_pipeline.classes_],
        "model_key": best_name,
        "model_type": type(best_pipeline[-1]).__name__,
        "metrics": {
            "accuracy": round(best_acc, 4),
            "samples": int(len(y)),
            "candidates": results,
        },
    }
    joblib.dump(bundle, output_path)
    print(f"Saved best model ({best_name}, acc={best_acc:.4f}) to {output_path}")
    return {
        "best_model": best_name,
        "accuracy": best_acc,
        "output_path": str(output_path),
        "candidates": results,
        "report": best_report,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train GestureGroove ML classifier.")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/gestures.csv"),
        help="Path to labeled landmark CSV.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("models/gesture_classifier.joblib"),
        help="Output path for serialized joblib model.",
    )
    parser.add_argument(
        "--model",
        choices=("best", "rf", "svm", "mlp"),
        default="best",
        help="Model family to train ('best' benchmarks all three).",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    args = parser.parse_args()

    train_and_save(
        data_path=args.data,
        output_path=args.output,
        model_choice=args.model,
        test_size=args.test_size,
    )


if __name__ == "__main__":
    main()
