import logging
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from config.config import (
    BERT_BATCH_SIZE,
    BERT_MAX_LENGTH,
    BERT_MODEL_NAME,
    BERT_POOLING,
    EMBEDDINGS_DIR,
)

logger = logging.getLogger(__name__)


class BERTimbauEmbedder:
    """Extrator de embeddings em batch usando BERTimbau."""

    def __init__(
        self,
        model_name: str = BERT_MODEL_NAME,
        max_length: int = BERT_MAX_LENGTH,
        batch_size: int = BERT_BATCH_SIZE,
        pooling: str = BERT_POOLING,
    ) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.max_length = max_length
        self.batch_size = batch_size
        self.pooling = pooling

        logger.info("Carregando %s no dispositivo: %s", model_name, self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

    def _pool(self, last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if self.pooling == "cls":
            return last_hidden_state[:, 0, :]

        # Mean pooling ponderado pela máscara de atenção (ignora tokens de padding)
        mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        sum_embeddings = torch.sum(last_hidden_state * mask_expanded, dim=1)
        sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
        return sum_embeddings / sum_mask

    @torch.no_grad()
    def encode(self, texts: Iterable[str]) -> np.ndarray:
        """Gera matriz de embeddings (N, hidden_size) para uma coleção de textos."""
        text_list = list(texts)
        all_embeddings = []

        for start in tqdm(
            range(0, len(text_list), self.batch_size),
            desc="Extraindo embeddings (BERTimbau)",
        ):
            batch_texts = text_list[start : start + self.batch_size]
            encoded = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)

            outputs = self.model(**encoded)
            pooled = self._pool(outputs.last_hidden_state, encoded["attention_mask"])
            all_embeddings.append(pooled.cpu().numpy())

        return np.vstack(all_embeddings)


def get_or_create_embeddings(
    texts: Iterable[str],
    split_name: str,
    embedder: BERTimbauEmbedder | None = None,
    force_recompute: bool = False,
) -> np.ndarray:
    """Carrega embeddings do cache .npy ou gera e salva em disco."""
    cache_path: Path = EMBEDDINGS_DIR / f"bertimbau_{BERT_POOLING}_{split_name}.npy"

    if cache_path.exists() and not force_recompute:
        logger.info("Carregando embeddings em cache: %s", cache_path)
        return np.load(cache_path)

    if embedder is None:
        embedder = BERTimbauEmbedder()

    embeddings = embedder.encode(texts)
    np.save(cache_path, embeddings)
    logger.info("Embeddings '%s' salvos em %s | Shape: %s", split_name, cache_path, embeddings.shape)
    return embeddings