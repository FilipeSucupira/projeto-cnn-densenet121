"""Métricas multiclasse (globais e por classe), matriz de confusão em % e gráficos comparativos."""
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
    return pd.DataFrame({
        "classe": class_names,
        "precision": np.round(p, 4),
        "recall": np.round(r, 4),
        "f1": np.round(f1, 4),
        "suporte": sup.astype(int),
    })


def top_confusions(y_true, y_pred, class_names: list[str], k: int = 10) -> pd.DataFrame:
    """Lista os top-k pares de confusão (classe real -> classe prevista), com contagem e % da classe real."""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    row_totals = cm.sum(axis=1)
    cm_off = cm.copy()
    np.fill_diagonal(cm_off, 0)
    flat = np.dstack(np.unravel_index(np.argsort(-cm_off, axis=None), cm_off.shape))[0][:k]
    rows = [
        {
            "classe_real": class_names[i],
            "classe_prevista": class_names[j],
            "erros": int(cm_off[i, j]),
            "pct_da_classe_real": round(100.0 * cm_off[i, j] / max(row_totals[i], 1), 1),
        }
        for i, j in flat
        if cm_off[i, j] > 0
    ]
    return pd.DataFrame(rows)


def plot_confusion_matrix(
    y_true,
    y_pred,
    class_names: list[str],
    title: str = "Matriz de Confusão (% por classe real)",
    normalize: bool = True,
    show_counts: bool = True,
    figsize: tuple[float, float] = (11.5, 9.2),
    ax=None,
):
    """Plota matriz de confusão com cores controladas pela PORCENTAGEM por classe real (0-100%).

    Quando `normalize=True` (padrão), cada linha soma 100% (diagonal = Recall da classe) e
    a escala de cores é fixada em [0, 100], eliminando o viés visual de classes desbalanceadas.
    """
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_pct = np.divide(cm.astype(float) * 100.0, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)

    created_fig = ax is None
    if created_fig:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    if normalize:
        data_plot = cm_pct
        vmin, vmax = 0.0, 100.0
        cbar_kws = {"label": "% da classe real"}
        annot = np.empty_like(cm, dtype=object)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                if cm[i, j] == 0:
                    annot[i, j] = ""
                elif show_counts:
                    annot[i, j] = f"{cm_pct[i, j]:.0f}%\n({cm[i, j]})"
                else:
                    annot[i, j] = f"{cm_pct[i, j]:.1f}%"
        fmt = ""
    else:
        data_plot = cm
        vmin, vmax = 0, None
        cbar_kws = {"label": "Contagem"}
        annot = True
        fmt = "d"

    sns.heatmap(
        data_plot,
        annot=annot,
        fmt=fmt,
        cmap="Blues",
        vmin=vmin,
        vmax=vmax,
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=True,
        cbar_kws=cbar_kws,
        linewidths=0.4,
        linecolor="#E2E8F0",
        annot_kws={"size": 7.5 if show_counts else 8.0},
        ax=ax,
    )
    ax.set_xlabel("Classe Prevista", fontweight="bold")
    ax.set_ylabel("Classe Real", fontweight="bold")
    ax.set_title(title, fontweight="bold", pad=10)
    ax.tick_params(axis="x", rotation=45)
    ax.tick_params(axis="y", rotation=0)
    if created_fig:
        plt.tight_layout()
    return fig, ax


def plot_delta_f1_per_class(
    rep_base: pd.DataFrame,
    rep_ft_a: pd.DataFrame,
    rep_ft_b: pd.DataFrame,
    title: str = "Ganho de F1 por Classe em Relação à Base Congelada (ΔF1 em pontos percentuais)",
):
    """Plota barras horizontais de ΔF1 (FT-A e FT-B menos Base Congelada) por classe."""
    df = pd.DataFrame({
        "classe": rep_base["classe"].values,
        "base": rep_base["f1"].values,
        "delta_A": (rep_ft_a["f1"].values - rep_base["f1"].values) * 100.0,
        "delta_B": (rep_ft_b["f1"].values - rep_base["f1"].values) * 100.0,
    }).sort_values("base", ascending=True)

    y = np.arange(len(df))
    h = 0.36
    fig, ax = plt.subplots(figsize=(11, 6.2))
    ax.barh(y + h / 2, df["delta_A"], height=h, label="Fine-Tuning A vs. Base Congelada", color="#0284C7")
    ax.barh(y - h / 2, df["delta_B"], height=h, label="Fine-Tuning B vs. Base Congelada", color="#0F766E")
    ax.axvline(0.0, color="#334155", linewidth=1.1)

    for yi, da, db in zip(y, df["delta_A"], df["delta_B"]):
        ax.text(da + (0.4 if da >= 0 else -0.4), yi + h / 2, f"{da:+.1f}", va="center",
                ha="left" if da >= 0 else "right", fontsize=8, color="#0369A1", fontweight="bold")
        ax.text(db + (0.4 if db >= 0 else -0.4), yi - h / 2, f"{db:+.1f}", va="center",
                ha="left" if db >= 0 else "right", fontsize=8, color="#115E59", fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels([f"{c} (base={b*100:.0f}%)" for c, b in zip(df["classe"], df["base"])], fontsize=9)
    ax.set_xlabel("Variação no F1-score (pontos percentuais)")
    ax.set_title(title, fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    return fig, ax
