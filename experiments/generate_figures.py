import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    precision_recall_curve,
    roc_curve,
    confusion_matrix,
    ConfusionMatrixDisplay
)


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

FIGURES.mkdir(parents=True, exist_ok=True)

plt.style.use("seaborn-v0_8-whitegrid")

plt.rcParams.update({
    "figure.figsize": (9, 6),
    "font.size": 12,
    "axes.titlesize": 15,
    "axes.labelsize": 12
})

COLORS = {
    "Isolation Forest": "#4387c5",
    "Autoencoder": "#d99a3b"
}


def save_figure(filename):
    plt.tight_layout()

    plt.savefig(
        FIGURES / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Saved: {filename}")


def main():

    print("Generating Final Project Figures")
    print("=" * 50)

    # Load final test metrics
    with open(
        RESULTS / "final_test_results.json"
    ) as file:

        results = json.load(file)

    models = results["models"]

    # Load saved predictions and anomaly scores
    datasets = {}

    for name in models:

        filename = (
            name.lower().replace(" ", "_")
        )

        with np.load(
            RESULTS / f"{filename}_test_scores.npz"
        ) as data:

            datasets[name] = {
                "labels": data["labels"],
                "scores": data["scores"],
                "predictions": data["predictions"]
            }

    # ==========================================
    # Figure 1: Precision-Recall Curve
    # ==========================================

    plt.figure()

    for name, data in datasets.items():

        precision, recall, _ = (
            precision_recall_curve(
                data["labels"],
                data["scores"]
            )
        )

        ap = models[name]["test_metrics"][
            "average_precision"
        ]

        plt.step(
            recall,
            precision,
            where="post",
            linewidth=2,
            color=COLORS[name],
            label=f"{name} (AP = {ap:.4f})"
        )

    baseline = results[
        "random_ranking_baseline_ap"
    ]

    plt.axhline(
        baseline,
        linestyle="--",
        color="gray",
        label=f"Baseline ({baseline:.4f})"
    )

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve — Test Dataset")

    plt.xlim(0, 1)
    plt.ylim(0, 1.02)

    plt.legend()

    save_figure("precision_recall_curve.png")

    # ==========================================
    # Figure 2: ROC Curve
    # ==========================================

    plt.figure()

    for name, data in datasets.items():

        fpr, tpr, _ = roc_curve(
            data["labels"],
            data["scores"]
        )

        auc = models[name]["test_metrics"][
            "roc_auc"
        ]

        plt.plot(
            fpr,
            tpr,
            linewidth=2,
            color=COLORS[name],
            label=f"{name} (AUC = {auc:.4f})"
        )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
        label="Random Classifier"
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve — Test Dataset")

    plt.legend(loc="lower right")

    save_figure("roc_curve.png")

    # ==========================================
    # Figure 3: Confusion Matrices
    # ==========================================

    fig, axes = plt.subplots(
        1, 2,
        figsize=(13, 5)
    )

    for ax, (name, data) in zip(
        axes,
        datasets.items()
    ):

        matrix = confusion_matrix(
            data["labels"],
            data["predictions"],
            labels=[0, 1]
        )

        display = ConfusionMatrixDisplay(
            confusion_matrix=matrix,
            display_labels=[
                "Legitimate",
                "Fraud"
            ]
        )

        display.plot(
            ax=ax,
            cmap="Blues",
            colorbar=False,
            values_format="d"
        )

        ax.set_title(name)
        ax.grid(False)

    fig.suptitle(
        "Final Test Confusion Matrices"
    )

    save_figure("confusion_matrices.png")

    # ==========================================
    # Figure 4: Final Metric Comparison
    # ==========================================

    metric_names = [
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
        "average_precision"
    ]

    metric_labels = [
        "Precision",
        "Recall",
        "F1-score",
        "ROC-AUC",
        "AP"
    ]

    x = np.arange(len(metric_names))
    width = 0.35

    plt.figure(figsize=(11, 6))

    for i, name in enumerate(models):

        metrics = models[name]["test_metrics"]

        values = [
            metrics[m]
            for m in metric_names
        ]

        bars = plt.bar(
            x + (i - 0.5) * width,
            values,
            width,
            label=name,
            color=COLORS[name]
        )

        plt.bar_label(
            bars,
            fmt="%.3f",
            padding=3,
            fontsize=9
        )

    plt.xticks(x, metric_labels)
    plt.ylabel("Score")
    plt.title("Final Fraud Detection Performance")
    plt.ylim(0, 1.1)

    plt.legend()

    save_figure("model_comparison.png")

    # ==========================================
    # Figure 5: Hyperparameter Tuning
    # ==========================================

    with open(
        RESULTS / "hyperparameter_tuning.json"
    ) as file:

        tuning = json.load(file)

    experiments = tuning["experiments"]

    labels = []
    scores = []
    colors = []

    for experiment in experiments:

        name = experiment["model"]

        short_name = (
            "IF" if name == "Isolation Forest"
            else "AE"
        )

        time_label = (
            "With Time"
            if experiment["include_time"]
            else "Without Time"
        )

        parameter = experiment["parameter"]

        labels.append(
            f"{short_name} | {parameter} | "
            f"{time_label}"
        )

        scores.append(
            experiment["metrics"][
                "average_precision"
            ]
        )

        colors.append(COLORS[name])

    plt.figure(figsize=(10, 7))

    bars = plt.barh(
        labels,
        scores,
        color=colors
    )

    plt.gca().invert_yaxis()

    plt.bar_label(
        bars,
        fmt="%.4f",
        padding=4,
        fontsize=10
    )

    plt.xlim(0, max(scores) * 1.2)
    plt.xlabel("Validation Average Precision")
    plt.title("Hyperparameter and Feature Ablation")

    save_figure("hyperparameter_tuning.png")

    # ==========================================
    # Figure 6: Computational Performance
    # ==========================================

    names = list(models.keys())

    training_times = [
        models[name]["training_seconds"]
        for name in names
    ]

    scoring_times = [
        models[name]["test_scoring_seconds"]
        for name in names
    ]

    x = np.arange(len(names))

    plt.figure()

    plt.bar(
        x - width / 2,
        training_times,
        width,
        label="Training"
    )

    plt.bar(
        x + width / 2,
        scoring_times,
        width,
        label="Scoring"
    )

    plt.xticks(x, names)
    plt.yscale("log")
    plt.ylabel("Execution Time (Seconds, Log Scale)")
    plt.title("Computational Performance")
    plt.legend()

    save_figure("runtime_comparison.png")

    # ==========================================
    # Figure 7: Initial Autoencoder Training
    # ==========================================

    with open(
        RESULTS / "autoencoder_validation.json"
    ) as file:

        autoencoder_results = json.load(file)

    loss = autoencoder_results["loss_history"]

    epochs = np.arange(
        1,
        len(loss) + 1
    )

    plt.figure()

    plt.plot(
        epochs,
        loss,
        marker="o",
        linewidth=2,
        color=COLORS["Autoencoder"]
    )

    plt.xlabel("Epoch")
    plt.ylabel("Mean Squared Error")

    plt.title(
        "Initial Autoencoder Training Loss\n"
        "(30 Inputs, 8 Latent Dimensions)"
    )

    save_figure("autoencoder_training_loss.png")

    print("\nAll figures generated successfully!")


if __name__ == "__main__":
    main()