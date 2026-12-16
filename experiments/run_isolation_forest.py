import json
import time
from pathlib import Path

import numpy as np

from sklearn.metrics import (
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

from src.isolation_forest import IsolationForest


# Project paths
ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "chronological_splits.npz"

RESULTS_PATH = ROOT / "results"


def select_threshold(y_true, scores):
    """
    Select the anomaly threshold that maximizes
    F1-score on the validation dataset.
    """
    precision, recall, thresholds = (
        precision_recall_curve(y_true, scores)
    )

    # The final precision-recall point
    # does not have a corresponding threshold.
    precision = precision[:-1]
    recall = recall[:-1]

    # Calculate F1 for every threshold
    denominator = precision + recall

    f1_scores = np.divide(
        2 * precision * recall,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator != 0
    )

    # Identify the best threshold
    best_index = np.argmax(f1_scores)

    best_threshold = thresholds[best_index]

    return float(best_threshold)


def evaluate_model(y_true, scores, threshold):
    """
    Evaluate anomaly detection performance.
    """
    predictions = (
        scores >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    metrics = {
        "threshold": float(threshold),

        "precision": float(
            precision_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),

        "f1_score": float(
            f1_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),

        "roc_auc": float(
            roc_auc_score(y_true, scores)
        ),

        "average_precision": float(
            average_precision_score(y_true, scores)
        ),

        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp)
    }

    return metrics


def main():

    print("Isolation Forest Experiment")
    print("=" * 40)

    # Load chronological data splits
    with np.load(DATA_PATH) as data:

        X_train = data["X_train"]
        X_val = data["X_val"]
        y_val = data["y_val"]

    print(f"Training shape: {X_train.shape}")
    print(f"Validation shape: {X_val.shape}")

    print(
        f"Validation frauds: {np.sum(y_val)}"
    )

    # Initialize our custom Isolation Forest
    forest = IsolationForest(
        n_estimators=100,
        max_samples=256,
        random_state=42
    )

    # Train using historical transactions only
    print("\nTraining Isolation Forest...")

    start_time = time.perf_counter()

    forest.fit(X_train)

    training_time = (
        time.perf_counter() - start_time
    )

    print(
        f"Training completed in "
        f"{training_time:.2f} seconds."
    )

    # Score validation observations
    print("\nScoring validation transactions...")

    start_time = time.perf_counter()

    val_scores = forest.score_samples(X_val)

    scoring_time = (
        time.perf_counter() - start_time
    )

    print(
        f"Scoring completed in "
        f"{scoring_time:.2f} seconds."
    )

    # Choose the threshold using validation labels
    best_threshold = select_threshold(
        y_val,
        val_scores
    )

    # Evaluate validation performance
    metrics = evaluate_model(
        y_val,
        val_scores,
        best_threshold
    )

    print("\nValidation Results")
    print("-" * 40)

    for name, value in metrics.items():

        if isinstance(value, float):
            print(f"{name}: {value:.6f}")

        else:
            print(f"{name}: {value}")

    print("\nConfusion Matrix")
    print("-" * 40)

    print(np.array([
        [
            metrics["true_negatives"],
            metrics["false_positives"]
        ],
        [
            metrics["false_negatives"],
            metrics["true_positives"]
        ]
    ]))

    # Record experiment configuration
    results = {
        "model": "Custom Isolation Forest",
        "split": "chronological",
        "n_estimators": 100,
        "max_samples": 256,
        "random_state": 42,
        "training_seconds": training_time,
        "validation_scoring_seconds": scoring_time,
        "validation_metrics": metrics
    }

    # Ensure results directory exists
    RESULTS_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save experiment metrics
    with open(
        RESULTS_PATH / "isolation_forest_validation.json",
        "w"
    ) as file:

        json.dump(results, file, indent=4)

    # Save scores for future visualizations
    np.savez_compressed(
        RESULTS_PATH / "isolation_forest_validation_scores.npz",
        scores=val_scores,
        labels=y_val,
        threshold=best_threshold
    )

    print("\nResults saved successfully!")


if __name__ == "__main__":
    main()
