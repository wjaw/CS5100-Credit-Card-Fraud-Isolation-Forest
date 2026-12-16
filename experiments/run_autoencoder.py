import json
import time
from pathlib import Path

import numpy as np

from src.autoencoder import Autoencoder
from src.standardization import Standardizer

from experiments.run_isolation_forest import (
    select_threshold,
    evaluate_model
)


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "chronological_splits.npz"

RESULTS_PATH = ROOT / "results"


def main():

    print("Autoencoder Experiment")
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

    # Standardize features using training data
    print("\nStandardizing features...")

    standardizer = Standardizer()

    X_train_scaled = (
        standardizer.fit_transform(X_train)
    )

    X_val_scaled = (
        standardizer.transform(X_val)
    )

    # Initialize our custom Autoencoder
    model = Autoencoder(
        input_dim=X_train.shape[1],
        hidden_dim=16,
        latent_dim=8,
        learning_rate=0.001,
        random_state=42
    )

    # Train using historical data only
    print("\nTraining Autoencoder...")

    start_time = time.perf_counter()

    model.fit(
        X_train_scaled,
        epochs=20,
        batch_size=256,
        verbose=True
    )

    training_time = (
        time.perf_counter() - start_time
    )

    print(
        f"\nTraining completed in "
        f"{training_time:.2f} seconds."
    )

    # Calculate validation reconstruction errors
    print("\nScoring validation transactions...")

    start_time = time.perf_counter()

    val_scores = model.score_samples(
        X_val_scaled
    )

    scoring_time = (
        time.perf_counter() - start_time
    )

    print(
        f"Scoring completed in "
        f"{scoring_time:.2f} seconds."
    )

    # Optimize threshold using validation labels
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

    # Save experiment configuration and results
    results = {
        "model": "Custom Autoencoder",
        "split": "chronological",
        "architecture": model.layer_sizes,
        "optimizer": "Adam",
        "learning_rate": 0.001,
        "epochs": 20,
        "batch_size": 256,
        "random_state": 42,
        "training_seconds": training_time,
        "validation_scoring_seconds": scoring_time,
        "loss_history": model.loss_history,
        "validation_metrics": metrics
    }

    RESULTS_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save evaluation metrics
    with open(
        RESULTS_PATH / "autoencoder_validation.json",
        "w"
    ) as file:

        json.dump(results, file, indent=4)

    # Save anomaly scores for visualizations
    np.savez_compressed(
        RESULTS_PATH / "autoencoder_validation_scores.npz",
        scores=val_scores,
        labels=y_val,
        threshold=best_threshold,
        loss_history=model.loss_history
    )

    # Save trained model parameters
    # and standardization statistics
    model_parameters = {
        "mean": standardizer.mean_,
        "std": standardizer.std_,
        "threshold": best_threshold,
        "layer_sizes": np.array(
            model.layer_sizes
        )
    }

    for i, weight in enumerate(model.weights):
        model_parameters[f"W{i}"] = weight

    for i, bias in enumerate(model.biases):
        model_parameters[f"b{i}"] = bias

    np.savez_compressed(
        RESULTS_PATH / "autoencoder_model.npz",
        **model_parameters
    )

    print("\nResults saved successfully!")


if __name__ == "__main__":
    main()
