import logging
from typing import Dict

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from config.config import (
    CV_FOLDS,
    EMBEDDING_PARAM_GRID,
    MAX_ITER,
    MODELS_DIR,
    RANDOM_STATE,
)

logger = logging.getLogger(__name__)


def build_embedding_pipelines() -> Dict[str, Pipeline]:
    """Define os pipelines de ML para rodar sobre os embeddings do BERTimbau."""
    return {
        "bertimbau_lr": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=MAX_ITER, random_state=RANDOM_STATE)),
            ]
        ),
        "bertimbau_svm": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LinearSVC(max_iter=MAX_ITER, random_state=RANDOM_STATE)),
            ]
        ),
    }


def train_embedding_models(
    X_train_emb: np.ndarray, y_train: pd.Series, save_models: bool = True
) -> Dict[str, Pipeline]:
    """Otimiza e treina modelos de ML usando os embeddings extraídos."""
    pipelines = build_embedding_pipelines()
    best_models: Dict[str, Pipeline] = {}

    for name, pipe in pipelines.items():
        logger.info("Otimizando '%s' via GridSearchCV (cv=%d)...", name, CV_FOLDS)
        grid = GridSearchCV(
            estimator=pipe,
            param_grid=EMBEDDING_PARAM_GRID,
            cv=CV_FOLDS,
            scoring="f1_macro",
            n_jobs=-1,
        )
        grid.fit(X_train_emb, y_train)
        best_model = grid.best_estimator_
        best_models[name] = best_model

        logger.info(
            "Melhor parâmetro para '%s': %s | F1-Macro (CV): %.4f",
            name,
            grid.best_params_,
            grid.best_score_,
        )

        if save_models:
            model_path = MODELS_DIR / f"pipeline_{name}.joblib"
            joblib.dump(best_model, model_path)
            logger.info("Modelo salvo em: %s", model_path)

    return best_models