"""Vector index: embed chunks and store them in a persistent Chroma collection.

We compute embeddings explicitly with sentence-transformers (rather than letting
Chroma download its own model) so the *same* model is used for documents and
queries, and so the choice is transparent/configurable.
"""

from __future__ import annotations

import json

import chromadb
from sentence_transformers import SentenceTransformer

from . import config


class VectorIndex:
    def __init__(self):
        config.STORE_DIR.mkdir(parents=True, exist_ok=True)
        self._embedder = SentenceTransformer(config.EMBED_MODEL)
        self._client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
        self._collection = self._client.get_or_create_collection(
            config.COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
        )

    # -- build -------------------------------------------------------------
    def is_empty(self) -> bool:
        return self._collection.count() == 0

    def embed(self, texts: list[str]) -> list[list[float]]:
        # bge models recommend a query prefix; docs are embedded plain.
        return self._embedder.encode(texts, show_progress_bar=False,
                                     normalize_embeddings=True).tolist()

    def build(self, chunks: list[dict]) -> None:
        """(Re)build the collection from scratch and persist chunks for BM25."""
        try:
            self._client.delete_collection(config.COLLECTION_NAME)
        except Exception:
            pass
        self._collection = self._client.get_or_create_collection(
            config.COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
        )

        texts = [c["text"] for c in chunks]
        embeddings = self._embedder.encode(
            texts, show_progress_bar=True, normalize_embeddings=True,
            batch_size=32,
        ).tolist()

        # Chroma has a per-add batch limit; insert in slices.
        B = 256
        for i in range(0, len(chunks), B):
            sl = slice(i, i + B)
            self._collection.add(
                ids=[c["id"] for c in chunks[sl]],
                documents=texts[sl],
                embeddings=embeddings[sl],
                metadatas=[c["metadata"] for c in chunks[sl]],
            )

        with open(config.CHUNKS_PATH, "w", encoding="utf-8") as f:
            json.dump(chunks, f)
        print(f"Indexed {len(chunks)} chunks into '{config.COLLECTION_NAME}'.")

    # -- query -------------------------------------------------------------
    def query(self, question: str, k: int) -> list[dict]:
        q_emb = self._embedder.encode(
            [f"Represent this sentence for searching relevant passages: {question}"],
            normalize_embeddings=True,
        ).tolist()
        res = self._collection.query(query_embeddings=q_emb, n_results=k)
        hits = []
        for _id, doc, meta, dist in zip(
            res["ids"][0], res["documents"][0],
            res["metadatas"][0], res["distances"][0],
        ):
            hits.append({"id": _id, "text": doc, "metadata": meta, "score": 1 - dist})
        return hits


def load_chunks() -> list[dict]:
    """Load the persisted chunks (used to rebuild BM25 at query time)."""
    if not config.CHUNKS_PATH.exists():
        return []
    with open(config.CHUNKS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)
