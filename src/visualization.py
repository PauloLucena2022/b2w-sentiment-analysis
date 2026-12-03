from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from config.config import CLASS_NAMES, FIGURES_DIR

sns.set_theme(style="dark")


def plot_distribution(
    df: pd.DataFrame, column: str, title: str, xlabel: str, ylabel: str, filename: str
) -> Path:
    """Gera e salva um gráfico de contagem de barras."""
    output_path = FIGURES_DIR / filename
    plt.figure(figsize=(7, 4))
    sns.countplot(data=df, x=column)
    plt.title(title, fontsize=13)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    return output_path


def plot_confusion_matrix(cm: np.ndarray, model_name: str) -> Path:
    """Gera e salva o heatmap da matriz de confusão."""
    output_path = FIGURES_DIR / f"matriz_confusao_{model_name}.png"
    plt.figure(figsize=(7, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
    )
    plt.xlabel("Classe Predita")
    plt.ylabel("Classe Real")
    plt.title(f"Matriz de Confusão - {model_name}")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    return output_path