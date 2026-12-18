"""Step 2 tool: answer questions from your own files (RAG = Retrieval-Augmented Generation).

  1. Split every document in docs/ into short overlapping chunks (~500 characters).
  2. Turn each chunk into a vector with an embedding model. Chunks with similar
     meaning get vectors that point in similar directions.
  3. For a question, embed it the same way and take the chunks with the highest
     cosine similarity. Those chunks go to the LLM as the "tool result".

The embedding model (multilingual-e5-small) understands Urdu and English in the same
vector space, so an Urdu question can find an English paragraph in your CV.
The index is rebuilt automatically when a file in docs/ changes.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import config

EMBED_MODEL = "intfloat/multilingual-e5-small"
DOCS_DIR = config.ROOT / "docs"
INDEX_PATH = config.MODELS_DIR / "rag_index.npz"


def chunk_text(text: str, size: int = 500, overlap: int = 100) -> list[str]:
    """Overlap means a sentence cut at a boundary still appears whole in one chunk."""
    text = " ".join(text.split())
    if len(text) <= size:
        return [text] if text else []
    chunks, start = [], 0
    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):  # try not to cut a word in half
            space = text.rfind(" ", start + size // 2, end)
            end = space if space > 0 else end
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = end - overlap
    return chunks


def read_file(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in (".txt", ".md"):
        return path.read_text("utf-8", errors="ignore")
    if suffix == ".pdf":
        from pypdf import PdfReader
        return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    if suffix == ".docx":
        import docx
        return "\n".join(p.text for p in docx.Document(path).paragraphs)
    return ""


def top_k(query_vec: np.ndarray, matrix: np.ndarray, k: int) -> list[int]:
    """Vectors are normalized, so a dot product IS the cosine similarity."""
    scores = matrix @ query_vec
    return list(np.argsort(-scores)[:k])


class DocSearch:
    def __init__(self, docs_dir: Path = DOCS_DIR):
        from sentence_transformers import SentenceTransformer

        self.docs_dir = docs_dir
        self.model = SentenceTransformer(EMBED_MODEL, cache_folder=str(config.MODELS_DIR / "embed"), device="cpu")
        self.chunks: list[dict] = []
        self.matrix = np.zeros((0, 384), dtype=np.float32)
        self.signature = ""
        self.refresh()

    def _files(self) -> list[Path]:
        if not self.docs_dir.exists():
            return []
        return sorted(p for p in self.docs_dir.rglob("*") if p.suffix.lower() in (".txt", ".md", ".pdf", ".docx"))

    def refresh(self) -> None:
        files = self._files()
        signature = json.dumps([(str(p), p.stat().st_mtime) for p in files])
        if signature == self.signature:
            return
        if INDEX_PATH.exists():
            saved = np.load(INDEX_PATH, allow_pickle=False)
            if str(saved["signature"]) == signature:
                self.chunks = json.loads(str(saved["chunks"]))
                self.matrix = saved["matrix"]
                self.signature = signature
                return
        self.chunks = [{"file": p.name, "text": c} for p in files for c in chunk_text(read_file(p))]
        if self.chunks:
            self.matrix = self.model.encode(["passage: " + c["text"] for c in self.chunks],
                                            normalize_embeddings=True).astype(np.float32)
        INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
        np.savez(INDEX_PATH, signature=signature, chunks=json.dumps(self.chunks, ensure_ascii=False),
                 matrix=self.matrix)
        self.signature = signature

    def search(self, question: str, k: int = 3) -> str:
        self.refresh()
        if not self.chunks:
            return f"Error: there are no documents in {self.docs_dir}."
        q = self.model.encode("query: " + question, normalize_embeddings=True)
        hits = [self.chunks[i] for i in top_k(q, self.matrix, k)]
        return "From your files:\n" + "\n".join(f"[{h['file']}] {h['text']}" for h in hits)
