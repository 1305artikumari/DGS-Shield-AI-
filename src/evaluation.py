"""Model evaluation metrics and plots."""

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def predict_probabilities(model: Any, domains: np.ndarray, model_type: str) -> np.ndarray:
    """Return a flat malicious-class probability array."""

    if model_type == "deep_learning":
        import tensorflow as tf

        domain_tensor = tf.convert_to_tensor(domains, dtype=tf.string)
        return np.asarray(model.predict(domain_tensor, verbose=0)).reshape(-1)
    return np.asarray(model.predict_proba(domains)[:, 1]).reshape(-1)


def evaluate_probabilities(
    labels: np.ndarray, probabilities: np.ndarray, threshold: float = 0.5
) -> dict[str, Any]:
    """Calculate classification metrics and supporting curve coordinates."""

    predictions = (probabilities >= threshold).astype(int)
    false_positive_rate, true_positive_rate, _ = roc_curve(labels, probabilities)
    precision_curve, recall_curve, _ = precision_recall_curve(labels, probabilities)
    return {
        "accuracy": accuracy_score(labels, predictions),
        "precision": precision_score(labels, predictions, zero_division=0),
        "recall": recall_score(labels, predictions, zero_division=0),
        "f1": f1_score(labels, predictions, zero_division=0),
        "roc_auc": roc_auc_score(labels, probabilities),
        "average_precision": average_precision_score(labels, probabilities),
        "confusion_matrix": confusion_matrix(labels, predictions).tolist(),
        "roc_curve": {
            "false_positive_rate": false_positive_rate,
            "true_positive_rate": true_positive_rate,
        },
        "precision_recall_curve": {
            "precision": precision_curve,
            "recall": recall_curve,
        },
    }


def save_evaluation_plots(
    name: str,
    labels: np.ndarray,
    probabilities: np.ndarray,
    output_dir: Path,
) -> None:
    """Save confusion matrix, ROC, and precision-recall plots."""

    output_dir.mkdir(parents=True, exist_ok=True)
    predictions = (probabilities >= 0.5).astype(int)

    figure, axis = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(
        labels,
        predictions,
        display_labels=["Legitimate", "DGA"],
        cmap="Blues",
        colorbar=False,
        ax=axis,
    )
    figure.tight_layout()
    figure.savefig(output_dir / f"{name}_confusion_matrix.png", dpi=160)
    plt.close(figure)

    false_positive_rate, true_positive_rate, _ = roc_curve(labels, probabilities)
    figure, axis = plt.subplots(figsize=(6, 5))
    axis.plot(
        false_positive_rate,
        true_positive_rate,
        label=f"AUC = {roc_auc_score(labels, probabilities):.4f}",
    )
    axis.plot([0, 1], [0, 1], "--", color="gray")
    axis.set(xlabel="False Positive Rate", ylabel="True Positive Rate", title="ROC Curve")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / f"{name}_roc_curve.png", dpi=160)
    plt.close(figure)

    precision, recall, _ = precision_recall_curve(labels, probabilities)
    figure, axis = plt.subplots(figsize=(6, 5))
    axis.plot(recall, precision)
    axis.set(
        xlabel="Recall", ylabel="Precision", title="Precision-Recall Curve"
    )
    figure.tight_layout()
    figure.savefig(output_dir / f"{name}_precision_recall_curve.png", dpi=160)
    plt.close(figure)


def save_training_plot(name: str, history: dict[str, list[float]], output_dir: Path) -> None:
    """Save neural-network accuracy and loss histories."""

    if not history:
        return
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(history.get("accuracy", []), label="Train")
    axes[0].plot(history.get("val_accuracy", []), label="Validation")
    axes[0].set(title="Accuracy", xlabel="Epoch")
    axes[0].legend()
    axes[1].plot(history.get("loss", []), label="Train")
    axes[1].plot(history.get("val_loss", []), label="Validation")
    axes[1].set(title="Loss", xlabel="Epoch")
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(output_dir / f"{name}_training_history.png", dpi=160)
    plt.close(figure)
