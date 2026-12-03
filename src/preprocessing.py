import logging
import re
from typing import Tuple

import emoji
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config.config import (
    LABEL_MAP,
    MIN_TEXT_LENGTH,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    TEST_FROM_TEMP_SIZE,
    TEST_VAL_SIZE,
)

logger = logging.getLogger(__name__)

HTML_TAG_RE = re.compile(r"<.*?>")
URL_RE = re.compile(r"http\S+|www\S+|https\S+", flags=re.MULTILINE)
WHITESPACE_RE = re.compile(r"\s+")


def map_rating_to_sentiment(rating: float) -> str | float:
    """Mapeia notas de 1 a 5 estrelas para 3 classes de sentimento."""
    if rating in (1, 2):
        return "Negativo"
    if rating == 3:
        return "Neutro"
    if rating in (4, 5):
        return "Positivo"
    return np.nan


def clean_text(text: str) -> str:
    """Remove HTML e URLs, converte emojis para texto em PT e normaliza espaços."""
    if not isinstance(text, str):
        return ""
    text = HTML_TAG_RE.sub(" ", text)
    text = URL_RE.sub("", text)
    text = emoji.demojize(text, language="pt")
    text = WHITESPACE_RE.sub(" ", text).strip()
    return text


def preprocess_corpus(df: pd.DataFrame) -> pd.DataFrame:
    """Aplica rotulagem e limpeza textual no corpus."""
    df = df.copy()
    df["sentimento"] = df["overall_rating"].apply(map_rating_to_sentiment)

    logger.info("Aplicando limpeza textual em %d registros...", len(df))
    df["texto_limpo"] = df["review_text"].apply(clean_text)

    df = df[df["texto_limpo"].str.len() >= MIN_TEXT_LENGTH].copy()
    logger.info("Registros restantes após filtro de tamanho mínimo: %d", len(df))
    return df


def balance_classes(df: pd.DataFrame) -> pd.DataFrame:
    """Realiza undersampling estratificado para igualar o número de amostras por classe."""
    n_per_class = int(df["sentimento"].value_counts().min())
    logger.info("Balanceando classes para %d amostras cada.", n_per_class)

    df_balanced = (
        df.groupby("sentimento", group_keys=False)
        .sample(n=n_per_class, random_state=RANDOM_STATE)
        .reset_index(drop=True)
    )
    df_balanced["label_sentimento"] = df_balanced["sentimento"].map(LABEL_MAP).astype(int)
    return df_balanced[["texto_limpo", "label_sentimento"]]


def split_dataset(
    df_balanced: pd.DataFrame, save_splits: bool = True
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Divide o dataset balanceado de forma estratificada (70% treino, 15% val, 15% teste)."""
    df_train, df_temp = train_test_split(
        df_balanced,
        test_size=TEST_VAL_SIZE,
        random_state=RANDOM_STATE,
        stratify=df_balanced["label_sentimento"],
    )
    df_val, df_test = train_test_split(
        df_temp,
        test_size=TEST_FROM_TEMP_SIZE,
        random_state=RANDOM_STATE,
        stratify=df_temp["label_sentimento"],
    )

    logger.info(
        "Splits gerados -> Treino: %d | Validação: %d | Teste: %d",
        len(df_train),
        len(df_val),
        len(df_test),
    )

    if save_splits:
        df_train.to_csv(PROCESSED_DATA_DIR / "train.csv", index=False)
        df_val.to_csv(PROCESSED_DATA_DIR / "val.csv", index=False)
        df_test.to_csv(PROCESSED_DATA_DIR / "test.csv", index=False)
        logger.info("Splits salvos em %s", PROCESSED_DATA_DIR)

    return df_train, df_val, df_test