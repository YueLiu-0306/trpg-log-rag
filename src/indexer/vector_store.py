"""Vector store: manages ChromaDB collection for TRPG log chunks.

Responsibilities:
1. Create / load a Chroma collection
2. Add chunks with embeddings and metadata
3. Query by vector similarity + metadata filtering
4. Delete collection (for re-ingestion)
"""

from typing import List, Dict, Any, Optional

import chromadb

import config
from src.models import Chunk
from src.indexer.embedder import get_embedder


class VectorStore:
    """ChromaDB-backed vector store for TRPG log chunks."""

    def __init__(
        self,
        db_path: str = None,
        collection_name: str = None,
    ):
        self.db_path = db_path or config.CHROMA_DB_PATH
        self.collection_name = collection_name or config.CHROMA_COLLECTION
        self._client: Optional[chromadb.ClientAPI] = None
        self._collection = None

    @property
    def client(self) -> chromadb.ClientAPI:
        if self._client is None:
            self._client = chromadb.PersistentClient(path=self.db_path)
        return self._client

    @property
    def collection(self):
        if self._collection is None:
            self._collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        return self._collection

    def add_chunks(self, chunks: List[Chunk]) -> int:
        """Embed and add chunks to the vector store.

        Args:
            chunks: List of Chunk objects.

        Returns:
            Number of chunks added.
        """
        if not chunks:
            return 0

        embedder = get_embedder()
        texts = [c.text for c in chunks]
        embeddings = embedder.embed(texts)

        ids = [c.chunk_id for c in chunks]
        metadatas = [c.to_dict() for c in chunks]

        # Chroma requires metadata values to be str, int, float, or bool
        # to_dict already handles this, but let's be safe
        for m in metadatas:
            for k, v in m.items():
                if v is None:
                    m[k] = ""

        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )

        return len(chunks)

    def query(
        self,
        query_text: str,
        top_k: int = None,
        where: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Query the vector store for similar chunks.

        Args:
            query_text: Natural language query.
            top_k: Number of results to return.
            where: Optional metadata filter (Chroma where clause).
                Examples:
                    {"session_id": 1}
                    {"event_type": "combat"}
                    {"scene": "古宅"}

        Returns:
            List of result dicts with keys:
                chunk_id, text, score, metadata
        """
        embedder = get_embedder()
        query_embedding = embedder.embed_one(query_text)

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k or config.DEFAULT_TOP_K,
            where=where,
        )

        # Format results
        formatted: List[Dict[str, Any]] = []
        if not results["ids"] or not results["ids"][0]:
            return formatted

        for i in range(len(results["ids"][0])):
            formatted.append({
                "chunk_id": results["ids"][0][i],
                "text": results["documents"][0][i],
                "score": 1.0 - results["distances"][0][i],  # Convert distance to similarity
                "metadata": results["metadatas"][0][i],
            })

        return formatted

    def count(self) -> int:
        """Return the number of chunks in the collection."""
        return self.collection.count()

    def reset(self):
        """Delete the collection and recreate it (for re-ingestion)."""
        try:
            self.client.delete_collection(self.collection_name)
        except Exception:
            pass
        self._collection = None  # Force re-creation on next access

    def get_all(self) -> List[Dict[str, Any]]:
        """Return all chunks in the store (for evaluation)."""
        results = self.collection.get()
        formatted: List[Dict[str, Any]] = []
        if not results["ids"]:
            return formatted

        for i in range(len(results["ids"])):
            formatted.append({
                "chunk_id": results["ids"][i],
                "text": results["documents"][i],
                "metadata": results["metadatas"][i],
            })

        return formatted
