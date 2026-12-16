import json
import time
import csv
from pathlib import Path

import numpy as np

from src.isolation_forest import IsolationForest
from src.autoencoder import Autoencoder
from src.standardization import Standardizer

from experiments.run_isolation_forest import (
    select_threshold,
    evaluate_model
)


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "chronological_splits.npz"

RESULTS_PATH = ROOT / "results"


def run_experiment(
    model_name,
    X_train,
    X_val,
    y_val,
    include_time,
    parameter
):

    start_time = time.perf_counter()

    if model_name == "Isolation Forest":

        model = IsolationForest(
            n_estimators=100,
            max_samples=parameter,
            random_state=42
        )

        model.fit(X_train)

        validation_input = X_val

    elif model_name == "Autoencoder":

        standardizer = Standardizer()

        X_train_scaled = (
            standardizer.fit_transform(X_train)
        )

        validation_input = (
            standardizer.transform(X_val)
        )

        model = Autoencoder(
            input_dim=X_train.shape[1],
            hidden_dim=16,
            latent_dim=parameter,
            learning_rate=0.001,
            random_state=42
        )

        model.fit(
            X_train_scaled,
            epochs=20,
            batch_size=256,
            verbose=False
        )

    else:
        raise ValueError("Unknown model.")

    training_time = (
        time.perf_counter() - start_time
    )

    # Calculate validation anomaly scores
    start_time = time.perf_counter()

    scores = model.score_samples(
        validation_input
    )

    scoring_time = (
        time.perf_counter() - start_time
    )

    # Select threshold using validation labels
    threshold = select_threshold(
        y_val,
        scores
    )

    metrics = evaluate_model(
        y_val,
        scores,
        threshold
    )

    result = {
        "model": model_name,
        "include_time": include_time,
        "parameter": parameter,
        "input_features": X_train.shape[1],
        "random_state": 42,
        "training_seconds": training_time,
        "scoring_seconds": scoring_time,
        "metrics": metrics
    }

    print(
        f"Precision: "
        f"{metrics['precision']:.6f}"
    )

    print(
        f"Recall: "
        f"{metrics['recall']:.6f}"
    )

    print(
        f"F1-score: "
        f"{metrics['f1_score']:.6f}"
    )

    print(
        f"ROC-AUC: "
        f"{metrics['roc_auc']:.6f}"
    )

    print(
        f"Average precision: "
        f"{metrics['average_precision']:.6f}"
    )

    print(
        f"False positives: "
        f"{metrics['false_positives']}"
    )

    print(
        f"True positives: "
        f"{metrics['true_positives']}"
    )

    return result


def main():

    print("Model Hyperparameter Tuning")
    print("=" * 50)

    # Load chronological splits
    with np.load(DATA_PATH) as data:

        X_train = data["X_train"]
        X_val = data["X_val"]
        y_val = data["y_val"]

    # Identify Time column from original CSV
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

    assert len(feature_names) == X_train.shape[1]

    time_index = feature_names.index("Time")

    all_results = []

    # Evaluate models with and without Time
    for include_time in [True, False]:

        if include_time:

            train_features = X_train
            val_features = X_val

        else:

            train_features = np.delete(
                X_train,
                time_index,
                axis=1
            )

            val_features = np.delete(
                X_val,
                time_index,
                axis=1
            )

        # Isolation Forest experiments
        for max_samples in [256, 512]:

            print("\n" + "=" * 50)
            print("Model: Isolation Forest")
            print(f"Include Time: {include_time}")
            print(f"Max samples: {max_samples}")
            print("-" * 50)

            result = run_experiment(
                model_name="Isolation Forest",
                X_train=train_features,
                X_val=val_features,
                y_val=y_val,
                include_time=include_time,
                parameter=max_samples
            )

            all_results.append(result)

        # Autoencoder experiments
        for latent_dim in [8, 4]:

            print("\n" + "=" * 50)
            print("Model: Autoencoder")
            print(f"Include Time: {include_time}")
            print(f"Latent dimension: {latent_dim}")
            print("-" * 50)

            result = run_experiment(
                model_name="Autoencoder",
                X_train=train_features,
                X_val=val_features,
                y_val=y_val,
                include_time=include_time,
                parameter=latent_dim
            )

            all_results.append(result)

    # Rank configurations by average precision
    ranked_results = sorted(
        all_results,
        key=lambda result: (
            result["metrics"]["average_precision"],
            result["metrics"]["f1_score"]
        ),
        reverse=True
    )

    print("\nExperiment Rankings")
    print("=" * 50)

    for rank, result in enumerate(
        ranked_results,
        start=1
    ):

        print(
            f"{rank}. {result['model']} | "
            f"Time: {result['include_time']} | "
            f"Parameter: {result['parameter']} | "
            f"AP: "
            f"{result['metrics']['average_precision']:.6f}"
            f" | F1: "
            f"{result['metrics']['f1_score']:.6f}"
        )

    # Select best configuration for each model
    best_models = {}

    for model_name in [
        "Isolation Forest",
        "Autoencoder"
    ]:

        best_models[model_name] = next(
            result
            for result in ranked_results
            if result["model"] == model_name
        )

    RESULTS_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save all configurations and winners
    with open(
        RESULTS_PATH / "hyperparameter_tuning.json",
        "w"
    ) as file:

        json.dump(
            {
                "split": "chronological",
                "selection_metric": "average_precision",
                "experiments": ranked_results,
                "best_models": best_models
            },
            file,
            indent=4
        )

    print("\nTuning results saved successfully!")


if __name__ == "__main__":
    main()