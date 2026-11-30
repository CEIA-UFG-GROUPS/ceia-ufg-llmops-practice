"""Text embedders: the `Embedder` protocol and the BGE-M3 implementation."""

import logging
from typing import Protocol, runtime_checkable

import numpy as np

from llmops_recap.config import Settings

logger = logging.getLogger(__name__)

BGE_M3_DIM = 1024


@runtime_checkable
class Embedder(Protocol):
    """Maps texts to L2-normalized float32 vectors of shape `(len(texts), dim)`."""

    dim: int

    def encode(self, texts: list[str]) -> np.ndarray: ...


def _cuda_available() -> bool:
    import torch  # heavy import, deferred until a real embedder is built

    return torch.cuda.is_available()


class BgeM3Embedder:
    """Dense BGE-M3 embeddings via sentence-transformers.

    `embedding_device="auto"` picks CUDA when available, otherwise CPU. The model is
    only downloaded/loaded on the first `encode` call.
    """

    dim = BGE_M3_DIM

    def __init__(self, settings: Settings, batch_size: int = 16) -> None:
        self.model_name = settings.embedding_model
        self.batch_size = batch_size
        if settings.embedding_device == "auto":
            self.device = "cuda" if _cuda_available() else "cpu"
        else:
            self.device = settings.embedding_device
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading embedding model %s on device %s", self.model_name, self.device)
            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = self._load().encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=len(texts) > self.batch_size,
        )
        return np.asarray(vectors, dtype=np.float32)
