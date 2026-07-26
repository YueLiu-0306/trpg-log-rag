"""Retriever: the core retrieval logic for TRPG Log RAG V1.

V1 implements the "retrieval" query strategy:
1. Embed the query
2. Vector search top-k in Chroma
3. Optional metadata filtering
4. Return chunks with scores

V2 will add:
- Intent classification (retrieval / temporal / reasoning)
- Temporal retrieval (expand along timeline)
- Reasoning retrieval (LLM post-processing)
"""

from typing import List, Dict, Any, Optional

import config
from src.indexer.vector_store import VectorStore


class Retriever:
    """TRPG log retriever with metadata filtering support."""

    def __init__(self, store: VectorStore = None):
        self.store = store or VectorStore()

    def retrieve(
        self,
        query: str,
        top_k: int = None,
        session_id: Optional[int] = None,
        scene: Optional[str] = None,
        event_type: Optional[str] = None,
        exclude_hidden: bool = True,
    ) -> List[Dict[str, Any]]:
        """Retrieve relevant chunks for a query.

        Args:
            query: Natural language query.
            top_k: Number of results (default from config).
            session_id: Filter by session number.
            scene: Filter by scene name (partial match not supported by Chroma).
            event_type: Filter by event type.
            exclude_hidden: If True, filter out hidden/暗骰 chunks.

        Returns:
            List of result dicts: chunk_id, text, score, metadata.
        """
        # Build metadata filter
        where: Dict[str, Any] = {}
        if session_id is not None:
            where["session_id"] = session_id
        if scene is not None:
            where["scene"] = scene
        if event_type is not None:
            where["event_type"] = event_type

        # Chroma doesn't support "not equal" in a simple way,
        # so for exclude_hidden we use a workaround:
        # we fetch more results and filter in Python.
        fetch_k = top_k or config.DEFAULT_TOP_K
        if exclude_hidden:
            fetch_k = fetch_k * 3  # Over-fetch to compensate for filtering

        results = self.store.query(
            query_text=query,
            top_k=fetch_k,
            where=where if where else None,
        )

        # Post-filter: exclude hidden
        if exclude_hidden:
            results = [r for r in results if not r["metadata"].get("is_hidden", False)]

        # Trim to top_k
        target_k = top_k or config.DEFAULT_TOP_K
        results = results[:target_k]

        return results

    def retrieve_with_context(
        self,
        query: str,
        top_k: int = None,
        context_window: int = 0,
        **kwargs,
    ) -> List[Dict[str, Any]]:
        """Retrieve chunks and optionally expand with neighboring chunks.

        Args:
            query: Natural language query.
            top_k: Number of primary results.
            context_window: Number of chunks before/after each result
                           to include as context (V2 feature, partially implemented).
            **kwargs: Passed to retrieve().

        Returns:
            List of result dicts with expanded context.
        """
        primary = self.retrieve(query, top_k=top_k, **kwargs)

        if context_window == 0 or not primary:
            return primary

        # Get all chunks to find neighbors
        all_chunks = self.store.get_all()
        if not all_chunks:
            return primary

        # Build index mapping for neighbor lookup
        chunk_ids = [c["chunk_id"] for c in all_chunks]
        id_to_index = {cid: i for i, cid in enumerate(chunk_ids)}

        expanded: List[Dict[str, Any]] = []
        seen_ids = set()

        for result in primary:
            cid = result["chunk_id"]
            if cid in id_to_index:
                idx = id_to_index[cid]
                start = max(0, idx - context_window)
                end = min(len(all_chunks), idx + context_window + 1)

                for j in range(start, end):
                    neighbor_cid = all_chunks[j]["chunk_id"]
                    if neighbor_cid not in seen_ids:
                        seen_ids.add(neighbor_cid)
                        chunk = all_chunks[j]
                        chunk["score"] = result["score"] if j == idx else 0.0
                        chunk["is_context"] = j != idx
                        expanded.append(chunk)
            else:
                if cid not in seen_ids:
                    seen_ids.add(cid)
                    result["is_context"] = False
                    expanded.append(result)

        return expanded
