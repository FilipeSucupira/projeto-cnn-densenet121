"""Métricas multiclasse (globais e por classe) e visualização de matriz de confusão."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)


def compute_metrics(y_true, y_pred) -> dict[str, float]:
    """Calcula métricas globais coerentes com classificação multiclasse desbalanceada."""
    return {
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def per_class_report(y_true, y_pred, class_names: list[str]) -> pd.DataFrame:
    """Retorna tabela com Precision, Recall, F1 e Suporte para cada classe."""
    p, r, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(class_names))), zero_division=0
    )
    df = pd.DataFrame({
        "classe": class_names,
        "precision": np.round(p, 4),
        "recall": np.round(r, 4),
        "f1": np.round(f1, 4),
        "suporte": sup.astype(int),
    })
    return df


def top_confusions(y_true, y_pred, class_names: list[str], k: int = 10) -> pd.DataFrame:
    """Lista os top-k pares de confusão (classe real -> classe prevista)."""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    np.fill_diagonal(cm, 0)
    flat = np.dstack(np.unravel_index(np.argsort(-cm, axis=None), cm.shape))[0][:k]
    rows = [
        {"classe_real": class_names[i], "classe_prevista": class_names[j], "erros": int(cm[i, j])}
        for i, j in flat
        if cm[i, j] > 0
    ]
    return pd.DataFrame(rows)


def plot_confusion_matrix(
    y_true,
    y_pred,
    class_names: list[str],
    title: str = "Matriz de Confusão",
    normalize: bool = False,
    figsize: tuple[int, int] = (11, 9),
):
    """Plota matriz de confusão (contagens absolutas ou normalizada por classe real)."""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_plot = np.divide(cm.astype(float), row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)
        fmt = ".2f"
    else:
        cm_plot = cm
        fmt = "d"

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        cm_plot,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=True,
        ax=ax,
    )
    ax.set_xlabel("Classe Prevista")
    ax.set_ylabel("Classe Real")
    ax.set_title(title)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    return fig, ax
