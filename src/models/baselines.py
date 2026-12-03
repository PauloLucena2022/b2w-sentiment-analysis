import logging
from typing import Dict

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from config.config import (
    BASELINE_PARAM_GRID,
    CV_FOLDS,
    MAX_ITER,
    MODELS_DIR,
    RANDOM_STATE,
)

logger = logging.getLogger(__name__)


def build_baseline_pipelines() -> Dict[str, Pipeline]:
    """Define os pipelines clássicos de ML com TF-IDF."""
    return {
        "lr": Pipeline(
            [
                ("tfidf", TfidfVectorizer()),
                ("clf", LogisticRegression(max_iter=MAX_ITER, random_state=RANDOM_STATE)),
            ]
        ),
        "svm": Pipeline(
            [
                ("tfidf", TfidfVectorizer()),
                ("clf", LinearSVC(max_iter=MAX_ITER, random_state=RANDOM_STATE)),
            ]
        ),
    }


def train_baselines(
    X_train: pd.Series, y_train: pd.Series, save_models: bool = True
) -> Dict[str, Pipeline]:
    """Otimiza e treina todos os modelos baseline via GridSearchCV."""
    pipelines = build_baseline_pipelines()
    best_models: Dict[str, Pipeline] = {}

    for name, pipe in pipelines.items():
        logger.info("Otimizando modelo '%s' via GridSearchCV (cv=%d)...", name, CV_FOLDS)
        grid = GridSearchCV(
            estimator=pipe,
            param_grid=BASELINE_PARAM_GRID,
            cv=CV_FOLDS,
            scoring="f1_macro",
            n_jobs=-1,
        )
        grid.fit(X_train, y_train)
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