"""Embedder: convert text to vector embeddings using sentence-transformers.

Default model: BAAI/bge-small-zh-v1.5
- Lightweight (~100MB), good Chinese performance
- 512-dim vectors
- Can be upgraded to BAAI/bge-m3 for better quality (8192 token context)

The embedder is a singleton — model loads once and stays in memory.
"""

import os
from typing import List, Optional

import config


_embedder_instance = None


class TextEmbedder:
    """Wrapper around sentence-transformers model for text embedding."""

    def __init__(
        self,
        model_name: str = None,
        device: str = None,
    ):
        self.model_name = model_name or config.EMBEDDING_MODEL
        self.device = device or config.EMBEDDING_DEVICE
        self._model = None

    @property
    def model(self) -> "SentenceTransformer":
        """Lazy-load the model on first use."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            print(f"[Embedder] Loading model: {self.model_name} on {self.device}...")
            self._model = SentenceTransformer(
                self.model_name,
                device=self.device,
            )
            print(f"[Embedder] Model loaded. Dim={self._model.get_sentence_embedding_dimension()}")
        return self._model

    def embed(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of texts into vectors.

        Args:
            texts: List of text strings.

        Returns:
            List of embedding vectors (each is a list of floats).
        """
        if not texts:
            return []

        embeddings = self.model.encode(
            texts,
            batch_size=32,
            show_progress_bar=False,
            normalize_embeddings=True,  # Cosine similarity
        )
        return embeddings.tolist()

    def embed_one(self, text: str) -> List[float]:
        """Embed a single text string."""
        return self.embed([text])[0]


def get_embedder() -> TextEmbedder:
    """Get the global embedder singleton."""
    global _embedder_instance
    if _embedder_instance is None:
        _embedder_instance = TextEmbedder()
    return _embedder_instance
