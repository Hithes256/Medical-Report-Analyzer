"""
rag_engine.py — FAISS vector store, sentence-transformer embeddings,
chunking, and RAG retrieval logic.

TWO indexes are maintained:
  • report_index  — in-memory, rebuilt for each uploaded report
  • kb_index      — persisted to disk (medical_kb.faiss + metadata)
"""

import os
import re
import json
import pickle
import hashlib
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np

# ─── Constants ─────────────────────────────────────────────────────────────────

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_DIM        = 384
CHUNK_SIZE           = 500
CHUNK_OVERLAP        = 100
EMBED_BATCH_SIZE     = 64
SIM_THRESHOLD        = 0.1

KB_FAISS_PATH    = "medical_kb.faiss"
KB_META_PATH     = "medical_kb_meta.pkl"
KB_MANIFEST_PATH = "medical_kb_manifest.json"


# ─── Embedding Model (singleton) ───────────────────────────────────────────────

_embedding_model = None

def get_embedding_model():
    """Load and cache the SentenceTransformer model (loaded once per process)."""
    global _embedding_model
    if _embedding_model is None:
        from sentence_transformers import SentenceTransformer
        print(f"[RAG] Loading embedding model: {EMBEDDING_MODEL_NAME}")
        _embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _embedding_model


def embed_texts(texts: list[str]) -> np.ndarray:
    """
    Embed a list of strings.
    Returns a (N, 384) float32 array, L2-normalised for cosine similarity.
    """
    model = get_embedding_model()
    all_embeddings = []

    for i in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[i : i + EMBED_BATCH_SIZE]
        embs = model.encode(batch, convert_to_numpy=True, show_progress_bar=False)
        all_embeddings.append(embs)

    matrix = np.vstack(all_embeddings).astype("float32")
    # L2 normalise so IndexFlatIP == cosine similarity
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1e-10, norms)
    matrix /= norms
    return matrix


# ─── Chunking ──────────────────────────────────────────────────────────────────

def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """
    Word-boundary-safe chunking with overlap.
    Splits on word boundaries rather than cutting mid-word.
    """
    if not text.strip():
        return []

    words = text.split()
    chunks = []
    current_chars = 0
    current_words: list[str] = []

    for word in words:
        current_words.append(word)
        current_chars += len(word) + 1  # +1 for space

        if current_chars >= chunk_size:
            chunks.append(" ".join(current_words))
            # Roll back by 'overlap' characters worth of words
            overlap_words: list[str] = []
            overlap_chars = 0
            for w in reversed(current_words):
                if overlap_chars + len(w) + 1 > overlap:
                    break
                overlap_words.insert(0, w)
                overlap_chars += len(w) + 1
            current_words = overlap_words
            current_chars = overlap_chars

    if current_words:
        chunks.append(" ".join(current_words))

    return [c for c in chunks if c.strip()]


# ─── FAISS Index Helpers ───────────────────────────────────────────────────────

def _build_faiss_index(embeddings: np.ndarray):
    """Build a new IndexFlatIP from an embedding matrix."""
    import faiss
    index = faiss.IndexFlatIP(EMBEDDING_DIM)
    index.add(embeddings)
    return index


def _search_index(index, query_emb: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
    """Search FAISS index. Returns (scores, indices) arrays."""
    import faiss
    query_emb = query_emb.reshape(1, -1).astype("float32")
    # Normalise query vector
    norm = np.linalg.norm(query_emb)
    if norm > 0:
        query_emb /= norm
    scores, indices = index.search(query_emb, top_k)
    return scores[0], indices[0]


# ─── In-Memory Report Index ────────────────────────────────────────────────────

class ReportIndex:
    """
    Transient (in-memory) FAISS index for the currently uploaded report.
    Rebuilt each time a new report is analysed.
    """

    def __init__(self):
        self.index   = None
        self.chunks  : list[str] = []
        self.metadata: list[dict] = []

    def build(self, text: str, source_name: str = "report") -> int:
        """Chunk → embed → index.  Returns number of chunks stored."""
        chunks = chunk_text(text)
        if not chunks:
            return 0

        embeddings = embed_texts(chunks)
        self.index    = _build_faiss_index(embeddings)
        self.chunks   = chunks
        self.metadata = [{"source": source_name, "chunk_idx": i} for i in range(len(chunks))]
        return len(chunks)

    def search(self, query: str, top_k: int = 4) -> list[dict]:
        """Search the report index. Returns list of {text, score, metadata}."""
        if self.index is None or not self.chunks:
            return []

        q_emb = embed_texts([query])
        scores, indices = _search_index(self.index, q_emb[0], top_k)

        results = []
        for score, idx in zip(scores, indices):
            if idx < 0 or idx >= len(self.chunks):
                continue
            if float(score) < SIM_THRESHOLD:
                continue
            results.append({
                "text"    : self.chunks[idx],
                "score"   : float(score),
                "metadata": self.metadata[idx],
                "source"  : "report",
            })
        return results

    def is_ready(self) -> bool:
        return self.index is not None


# ─── Persistent KB Index ───────────────────────────────────────────────────────

class KnowledgeBaseIndex:
    """
    Persistent FAISS index for the medical knowledge base.
    Backed by files: medical_kb.faiss / medical_kb_meta.pkl / medical_kb_manifest.json
    """

    def __init__(self):
        self.index   = None
        self.chunks  : list[str] = []
        self.metadata: list[dict] = []
        self.manifest: dict = {}
        self._load()

    # ── Persistence ─────────────────────────────────────────────────────────

    def _load(self):
        """Load existing KB from disk if present."""
        try:
            import faiss
            if os.path.exists(KB_FAISS_PATH) and os.path.exists(KB_META_PATH):
                self.index = faiss.read_index(KB_FAISS_PATH)
                with open(KB_META_PATH, "rb") as f:
                    data = pickle.load(f)
                self.chunks   = data.get("chunks", [])
                self.metadata = data.get("metadata", [])
                print(f"[KB] Loaded {len(self.chunks)} chunks from disk.")

            if os.path.exists(KB_MANIFEST_PATH):
                with open(KB_MANIFEST_PATH, "r") as f:
                    self.manifest = json.load(f)
        except Exception as e:
            print(f"[KB] Load error (starting fresh): {e}")
            self.index    = None
            self.chunks   = []
            self.metadata = []
            self.manifest = {}

    def _save(self):
        """Persist KB to disk."""
        import faiss
        if self.index is not None:
            faiss.write_index(self.index, KB_FAISS_PATH)
        with open(KB_META_PATH, "wb") as f:
            pickle.dump({"chunks": self.chunks, "metadata": self.metadata}, f)
        with open(KB_MANIFEST_PATH, "w") as f:
            json.dump(self.manifest, f, indent=2)

    # ── Ingestion ────────────────────────────────────────────────────────────

    def add_document(
        self,
        text: str,
        filename: str,
        file_md5: str,
        category: str = "general",
    ) -> int:
        """
        Add a document to the KB.
        Skips if already indexed (MD5 deduplication).
        Returns number of NEW chunks added, or -1 if duplicate.
        """
        if file_md5 in self.manifest:
            print(f"[KB] Duplicate detected, skipping: {filename}")
            return -1

        chunks = chunk_text(text)
        if not chunks:
            return 0

        embeddings = embed_texts(chunks)
        new_meta = [
            {
                "source"   : filename,
                "category" : category,
                "chunk_idx": i,
                "md5"      : file_md5,
            }
            for i in range(len(chunks))
        ]

        if self.index is None:
            self.index = _build_faiss_index(embeddings)
        else:
            self.index.add(embeddings)

        self.chunks.extend(chunks)
        self.metadata.extend(new_meta)

        self.manifest[file_md5] = {
            "filename" : filename,
            "chunks"   : len(chunks),
            "category" : category,
            "timestamp": datetime.now().isoformat(),
        }

        self._save()
        return len(chunks)

    def remove_document(self, file_md5: str) -> bool:
        """
        Remove a document from the KB by MD5.
        Rebuilds the FAISS index from scratch (FAISS has no delete).
        Returns True if found and removed.
        """
        if file_md5 not in self.manifest:
            return False

        # Filter out chunks belonging to this file
        keep_indices = [
            i for i, m in enumerate(self.metadata) if m.get("md5") != file_md5
        ]
        self.chunks   = [self.chunks[i] for i in keep_indices]
        self.metadata = [self.metadata[i] for i in keep_indices]
        del self.manifest[file_md5]

        # Rebuild FAISS index
        if self.chunks:
            embeddings = embed_texts(self.chunks)
            self.index = _build_faiss_index(embeddings)
        else:
            self.index = None

        self._save()
        return True

    # ── Search ───────────────────────────────────────────────────────────────

    def search(self, query: str, top_k: int = 2) -> list[dict]:
        """Search the KB. Returns list of {text, score, metadata}."""
        if self.index is None or not self.chunks:
            return []

        q_emb = embed_texts([query])
        scores, indices = _search_index(self.index, q_emb[0], top_k)

        results = []
        for score, idx in zip(scores, indices):
            if idx < 0 or idx >= len(self.chunks):
                continue
            if float(score) < SIM_THRESHOLD:
                continue
            results.append({
                "text"    : self.chunks[idx],
                "score"   : float(score),
                "metadata": self.metadata[idx],
                "source"  : "kb",
            })
        return results

    def is_ready(self) -> bool:
        return self.index is not None and len(self.chunks) > 0

    def stats(self) -> dict:
        return {
            "total_chunks"   : len(self.chunks),
            "total_documents": len(self.manifest),
            "documents"      : list(self.manifest.values()),
            "manifest"       : self.manifest,
        }


# ─── Unified Retriever ─────────────────────────────────────────────────────────

class RAGRetriever:
    """
    Top-level retriever that combines report_index and kb_index.
    """

    def __init__(self):
        self.report_index = ReportIndex()
        self.kb_index     = KnowledgeBaseIndex()

    def index_report(self, text: str, source_name: str = "report") -> int:
        """Index a new report (replaces previous report index)."""
        return self.report_index.build(text, source_name)

    def retrieve(
        self,
        query: str,
        source: str = "both",  # "report" | "kb" | "both"
        top_k_report: int = 4,
        top_k_kb: int = 2,
    ) -> str:
        """
        Retrieve relevant context for a query.
        Returns a single concatenated context string.
        """
        results: list[dict] = []

        if source in ("report", "both") and self.report_index.is_ready():
            results.extend(self.report_index.search(query, top_k=top_k_report))

        if source in ("kb", "both") and self.kb_index.is_ready():
            results.extend(self.kb_index.search(query, top_k=top_k_kb))

        # Sort by score descending
        results.sort(key=lambda r: r["score"], reverse=True)

        if not results:
            return ""

        parts = []
        for r in results:
            src_label = "[REPORT]" if r["source"] == "report" else "[KNOWLEDGE BASE]"
            parts.append(f"{src_label}\n{r['text']}")

        return "\n\n---\n\n".join(parts)

    def add_to_kb(
        self,
        text: str,
        filename: str,
        file_md5: str,
        category: str = "general",
    ) -> int:
        return self.kb_index.add_document(text, filename, file_md5, category)

    def remove_from_kb(self, file_md5: str) -> bool:
        return self.kb_index.remove_document(file_md5)

    def kb_stats(self) -> dict:
        return self.kb_index.stats()
