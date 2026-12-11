"""Shared evaluation: accuracy, macro-F1, per-class report and confusion-matrix figure."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score


def summarise(y: np.ndarray, pred: np.ndarray, names: list[str]) -> dict:
    report = classification_report(y, pred, labels=range(len(names)), target_names=names,
                                   output_dict=True, zero_division=0)
    return {
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "macro_f1": round(float(f1_score(y, pred, average="macro")), 4),
        "per_class_f1": {n: round(report[n]["f1-score"], 3) for n in names},
    }


def top_k_accuracy(y: np.ndarray, probs: np.ndarray, k: int = 3) -> float:
    top = np.argsort(probs, axis=1)[:, -k:]
    return round(float((top == y[:, None]).any(1).mean()), 4)


def plot_confusion(y: np.ndarray, pred: np.ndarray, names: list[str], title: str, path: Path) -> None:
    cm = confusion_matrix(y, pred, labels=range(len(names)), normalize="true")
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(names)), names, rotation=50, ha="right", fontsize=9)
    ax.set_yticks(range(len(names)), names, fontsize=9)
    for i in range(len(names)):
        for j in range(len(names)):
            if cm[i, j] >= 0.05:
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if cm[i, j] > 0.5 else "black")
    ax.set(xlabel="Predicted", ylabel="True", title=title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
