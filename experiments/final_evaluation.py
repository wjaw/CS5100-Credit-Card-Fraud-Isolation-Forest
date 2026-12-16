import csv
import json
import time
from pathlib import Path

import numpy as np

from src.isolation_forest import IsolationForest
from src.autoencoder import Autoencoder
from src.standardization import Standardizer

from experiments.run_isolation_forest import (
    evaluate_model
)


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "chronological_splits.npz"

RESULTS_PATH = ROOT / "results"


def select_features(X, include_time, time_index):
    """
    Apply the selected feature configuration.
    """
    if include_time:
        return X

    return np.delete(X, time_index, axis=1)


def train_model(config, X_train):
    """
    Reconstruct a model using its selected validation configuration.
    """
    model_name = config["model"]
    parameter = config["parameter"]
    seed = config["random_state"]

    standardizer = None

    if model_name == "Isolation Forest":

        model = IsolationForest(
            n_estimators=100,
            max_samples=parameter,
            random_state=seed
        )

        model.fit(X_train)

    elif model_name == "Autoencoder":

        standardizer = Standardizer()

        X_train = standardizer.fit_transform(
            X_train
        )

        model = Autoencoder(
            input_dim=X_train.shape[1],
            hidden_dim=16,
            latent_dim=parameter,
            learning_rate=0.001,
            random_state=seed
        )

        model.fit(
            X_train,
            epochs=20,
            batch_size=256,
            verbose=False
        )

    else:
        raise ValueError("Unknown model.")

    return model, standardizer


def main():

    print("Final Held-Out Test Evaluation")
    print("=" * 50)

    # Load selected model configurations
    with open(
        RESULTS_PATH / "hyperparameter_tuning.json",
        "r"
    ) as file:

        tuning_results = json.load(file)

    best_models = tuning_results["best_models"]

    # Identify the Time feature
    with open(
        ROOT / "data" / "creditcard.csv",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        columns = next(csv.reader(file))

    feature_names = [
        name for name in columns
        if name != "Class"
    ]

    time_index = feature_names.index("Time")

    # Load historical training and validation data
    with np.load(DATA_PATH) as data:

        X_train = data["X_train"]
        X_val = data["X_val"]
        y_val = data["y_val"]

    trained_models = {}

    # Train and verify both selected models
    for model_name, config in best_models.items():

        print("\n" + "=" * 50)
        print(f"Preparing {model_name}")
        print("=" * 50)

        include_time = config["include_time"]

        threshold = config["metrics"]["threshold"]

        train_features = select_features(
            X_train,
            include_time,
            time_index
        )

        val_features = select_features(
            X_val,
            include_time,
            time_index
        )

        start_time = time.perf_counter()

        model, standardizer = train_model(
            config,
            train_features
        )

        training_time = (
            time.perf_counter() - start_time
        )

        if standardizer is not None:

            val_features = standardizer.transform(
                val_features
            )

        val_scores = model.score_samples(
            val_features
        )

        val_metrics = evaluate_model(
            y_val,
            val_scores,
            threshold
        )

        # Verify that the model reproduces the saved validation performance.
        for metric in [
            "average_precision",
            "f1_score"
        ]:

            if not np.isclose(
                val_metrics[metric],
                config["metrics"][metric],
                rtol=1e-6,
                atol=1e-8
            ):

                raise RuntimeError(
                    f"{model_name}: validation "
                    f"{metric} does not match "
                    "the tuning experiment."
                )

        print("Validation reproduction passed!")

        print(f"Include Time: {include_time}")
        print(f"Parameter: {config['parameter']}")
        print(f"Frozen threshold: {threshold:.6f}")

        trained_models[model_name] = {
            "model": model,
            "standardizer": standardizer,
            "config": config,
            "training_time": training_time
        }

    # Access test data only after both selected models have been verified.
    print("\nLoading held-out test dataset...")

    with np.load(DATA_PATH) as data:

        X_test = data["X_test"]
        y_test = data["y_test"]

    print(f"Test shape: {X_test.shape}")
    print(f"Test frauds: {np.sum(y_test)}")

    baseline = float(np.mean(y_test))

    final_results = {
        "split": "chronological",
        "test_transactions": len(X_test),
        "test_frauds": int(np.sum(y_test)),
        "random_ranking_baseline_ap": baseline,
        "models": {}
    }

    # Evaluate the frozen models
    for model_name, entry in trained_models.items():

        model = entry["model"]
        standardizer = entry["standardizer"]
        config = entry["config"]

        threshold = config["metrics"]["threshold"]

        test_features = select_features(
            X_test,
            config["include_time"],
            time_index
        )

        if standardizer is not None:

            test_features = standardizer.transform(
                test_features
            )

        # Calculate final anomaly scores
        start_time = time.perf_counter()

        test_scores = model.score_samples(
            test_features
        )

        scoring_time = (
            time.perf_counter() - start_time
        )

        # Apply the frozen validation threshold
        metrics = evaluate_model(
            y_test,
            test_scores,
            threshold
        )

        print("\n" + "=" * 50)
        print(f"{model_name} - Final Test Results")
        print("=" * 50)

        for name, value in metrics.items():

            if isinstance(value, float):
                print(f"{name}: {value:.6f}")

            else:
                print(f"{name}: {value}")

        print(
            f"Training time: "
            f"{entry['training_time']:.4f}s"
        )

        print(
            f"Scoring time: "
            f"{scoring_time:.4f}s"
        )

        print("\nConfusion Matrix")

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

        final_results["models"][model_name] = {
            "configuration": config,
            "training_seconds": entry["training_time"],
            "test_scoring_seconds": scoring_time,
            "test_metrics": metrics
        }

        # Save anomaly scores
        filename = (
            model_name.lower().replace(" ", "_")
        )

        np.savez_compressed(
            RESULTS_PATH / f"{filename}_test_scores.npz",
            scores=test_scores,
            labels=y_test,
            threshold=threshold,
            predictions=(
                test_scores >= threshold
            ).astype(int)
        )

    # Save final results
    with open(
        RESULTS_PATH / "final_test_results.json",
        "w"
    ) as file:

        json.dump(
            final_results,
            file,
            indent=4
        )

    print("\nFinal Model Comparison")
    print("=" * 50)

    print(
        f"Random ranking baseline AP: "
        f"{baseline:.6f}"
    )

    for name, result in final_results["models"].items():

        metrics = result["test_metrics"]

        print(
            f"{name} | "
            f"AP: {metrics['average_precision']:.6f} | "
            f"F1: {metrics['f1_score']:.6f} | "
            f"Recall: {metrics['recall']:.6f}"
        )

    print("\nFinal results saved successfully!")


if __name__ == "__main__":
    main()