import logging
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from config.config import CLASS_NAMES, METRICS_DIR
from src.visualization import plot_confusion_matrix

logger = logging.getLogger(__name__)


def evaluate_model(
    y_true: pd.Series, y_pred: np.ndarray, model_name: str
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Calcula métricas, salva CSV/relatório e gera a matriz de confusão."""
    results = pd.DataFrame(
        {
            "Modelo": [model_name],
            "Accuracy": [accuracy_score(y_true, y_pred)],
            "Precision": [precision_score(y_true, y_pred, average="macro")],
            "Recall": [recall_score(y_true, y_pred, average="macro")],
            "F1-Score": [f1_score(y_true, y_pred, average="macro")],
        }
    )

    csv_path = METRICS_DIR / f"desempenho_{model_name}.csv"
    results.to_csv(csv_path, index=False, encoding="utf-8-sig")

    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES)
    report_path = METRICS_DIR / f"classification_report_{model_name}.txt"
    report_path.write_text(report, encoding="utf-8")

    cm = confusion_matrix(y_true, y_pred)
    fig_path = plot_confusion_matrix(cm, model_name)

    logger.info(
        "\n--- Resultados [%s] ---\n%s\n%s",
        model_name,
        results.to_string(index=False),
        report,
    )
    logger.info("Métricas salvas em %s e matriz em %s", csv_path, fig_path)

    return results, cm