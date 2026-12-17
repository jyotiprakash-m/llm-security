import hashlib
import os
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import faiss
import litellm
import numpy as np
from pypdf import PdfReader

from gateway import GatewayClient, GuardrailBlocked


@dataclass(frozen=True)
class IngestLimits:
    """Per-session caps on what can be ingested (LLM06: unbounded consumption)."""

    max_files: int = 5  # files per upload
    max_file_bytes: int = 20 * 1024 * 1024
    max_pages: int = 200  # pages per file
    max_chunks: int = 1500  # total chunks per session

    @classmethod
    def from_env(cls) -> "IngestLimits":
        d = cls()
        return cls(
            max_files=int(os.getenv("MAX_FILES_PER_UPLOAD", d.max_files)),
            max_file_bytes=int(float(os.getenv("MAX_FILE_MB", d.max_file_bytes / 2**20)) * 2**20),
            max_pages=int(os.getenv("MAX_PAGES_PER_FILE", d.max_pages)),
            max_chunks=int(os.getenv("MAX_CHUNKS_PER_SESSION", d.max_chunks)),
        )


class IngestLimitError(Exception):
    """An upload exceeded a configured cap; the message is user-facing."""


def _chunk_text(text: str, chunk_size: int = 1500, overlap: int = 200) -> list[str]:
    """Split text into overlapping character chunks."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    chunks: list[str] = []
    start = 0
    step = max(chunk_size - overlap, 1)
    while start < len(cleaned):
        chunks.append(cleaned[start : start + chunk_size])
        start += step
    return chunks


def extract_pdf_chunks(file_path: str, max_pages: int | None = None) -> list[dict]:
    """Extract overlapping text chunks with source metadata from a PDF."""
    path = Path(file_path)
    reader = PdfReader(path)
    if max_pages is not None and len(reader.pages) > max_pages:
        raise IngestLimitError(
            f"{path.name} has {len(reader.pages)} pages (limit {max_pages})."
        )
    records: list[dict] = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        for chunk in _chunk_text(text):
            records.append(
                {"source": path.name, "page": page_num, "text": chunk}
            )
    return records


class FaissKnowledgeStore:
    """In-memory FAISS vector store; embeddings and scans go via the gateway."""

    def __init__(
        self,
        gateway: GatewayClient,
        embed_model: str = "text-embedding-3-small",
        limits: IngestLimits | None = None,
    ) -> None:
        self.gateway = gateway
        self.embed_model = embed_model
        self.limits = limits or IngestLimits()
        self._hashes: set[str] = set()
        self._lock = threading.Lock()
        self.index: faiss.IndexFlatIP | None = None
        self.chunks: list[dict] = []
        self.files: list[str] = []

    def _embed(self, texts: list[str]) -> np.ndarray:
        """Compute L2-normalized embeddings for knowledge store indexing/search."""
        vectors: list[list[float]] = []
        batch_size = 64
        for i in range(0, len(texts), batch_size):
            resp = litellm.embedding(
                model=self.embed_model,
                custom_llm_provider="openai",
                api_base=self.gateway.api_base,
                api_key=self.gateway.api_key,
                input=texts[i : i + batch_size],
            )
            vectors.extend(item["embedding"] for item in resp.data)
        arr = np.asarray(vectors, dtype="float32")
        faiss.normalize_L2(arr)
        return arr

    def add_pdfs(self, file_paths: list[str]) -> str:
        """Parse and index PDFs into FAISS, enforcing the ingest limits."""
        with self._lock:
            try:
                return self._add_pdfs(file_paths)
            except IngestLimitError as exc:
                return f"Blocked: {exc} Nothing was indexed."

    def _add_pdfs(self, file_paths: list[str]) -> str:
        lim = self.limits
        if len(file_paths) > lim.max_files:
            raise IngestLimitError(f"Too many files ({len(file_paths)}; limit {lim.max_files}).")

        # Cheap checks first: size, then skip files already indexed (same bytes).
        todo: list[tuple[str, str]] = []
        skipped: list[str] = []
        for path in file_paths:
            name = Path(path).name
            if os.path.getsize(path) > lim.max_file_bytes:
                raise IngestLimitError(
                    f"{name} exceeds the {lim.max_file_bytes / 2**20:g} MB file limit."
                )
            digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
            if digest in self._hashes:
                skipped.append(name)
            else:
                todo.append((path, digest))
        if not todo:
            return f"Already indexed: {', '.join(skipped)}. Total: {len(self.chunks)} chunks."

        new_chunks: list[dict] = []
        added_files: list[str] = []
        for path, _ in todo:
            extracted = extract_pdf_chunks(path, max_pages=lim.max_pages)
            if extracted:
                new_chunks.extend(extracted)
                added_files.append(Path(path).name)

        if not new_chunks:
            self._hashes.update(d for _, d in todo)
            return "No extractable text found in the uploaded PDF(s)."

        # Enforce the session chunk cap before spending any guardrail/embedding calls.
        if len(self.chunks) + len(new_chunks) > lim.max_chunks:
            raise IngestLimitError(
                f"Session limit of {lim.max_chunks} chunks would be exceeded "
                f"({len(self.chunks)} indexed + {len(new_chunks)} new)."
            )

        # Clean every chunk through the gateway guardrails: flagged phrases are
        # replaced with [REMOVED] and PII is masked, so the rest of the text is kept.
        # Only a chunk that can't be cleaned at all is quarantined (dropped).
        results = self.gateway.scan_many([c["text"] for c in new_chunks])
        clean_chunks: list[dict] = []
        quarantined: list[str] = []
        masked: list[str] = []
        for chunk, result in zip(new_chunks, results):
            where = f"{chunk['source']} p.{chunk['page']}"
            if isinstance(result, GuardrailBlocked):
                quarantined.append(f"{where} ({result.guardrail})")
                continue
            text, removals = result
            masked.extend(f"{where} ({r})" for r in removals)
            clean_chunks.append({**chunk, "text": text})
        new_chunks = clean_chunks
        added_files = [
            n for n in added_files if any(c["source"] == n for c in new_chunks)
        ]
        note = ""
        if masked:
            shown = "; ".join(masked[:5])
            more = f" (+{len(masked) - 5} more)" if len(masked) > 5 else ""
            note += f" Removed {len(masked)} flagged item(s), rest of the text kept: {shown}{more}."
        if quarantined:
            shown = "; ".join(quarantined[:5])
            more = f" (+{len(quarantined) - 5} more)" if len(quarantined) > 5 else ""
            note += f" Quarantined {len(quarantined)} chunk(s) that could not be cleaned: {shown}{more}."
        self._hashes.update(d for _, d in todo)
        if skipped:
            note += f" Already indexed, skipped: {', '.join(skipped)}."
        if not new_chunks:
            return f"Nothing indexed.{note}"

        embeddings = self._embed([c["text"] for c in new_chunks])
        if self.index is None:
            self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings)
        self.chunks.extend(new_chunks)
        for name in added_files:
            if name not in self.files:
                self.files.append(name)

        return (
            f"Indexed {len(new_chunks)} chunks from {', '.join(added_files)}. "
            f"Total: {len(self.chunks)} chunks across {len(self.files)} file(s)."
            f"{note}"
        )

    def search(self, query: str, top_k: int = 4) -> list[dict]:
        """Return top-k relevant chunks for the given query."""
        if self.index is None or not self.chunks:
            return []
        q_vec = self._embed([query])
        k = min(top_k, len(self.chunks))
        scores, indices = self.index.search(q_vec, k)
        results: list[dict] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0:
                item = dict(self.chunks[idx])
                item["score"] = float(score)
                results.append(item)
        return results

    def clear(self) -> str:
        """Clear all indexed documents and reset FAISS."""
        with self._lock:
            self.index = None
            self.chunks.clear()
            self.files.clear()
            self._hashes.clear()
        return "Knowledge store cleared."


class SessionStores:
    """One isolated FaissKnowledgeStore per browser session (LRU-capped)."""

    def __init__(self, gateway: GatewayClient, max_sessions: int = 50) -> None:
        self.gateway = gateway
        self.max_sessions = max_sessions
        self._stores: OrderedDict[str, FaissKnowledgeStore] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, session_id: str | None, create: bool = False) -> FaissKnowledgeStore | None:
        """Return the session's store; only upload paths create one."""
        if not session_id:
            return None
        with self._lock:
            store = self._stores.get(session_id)
            if store is not None:
                self._stores.move_to_end(session_id)
            elif create:
                store = FaissKnowledgeStore(self.gateway, limits=IngestLimits.from_env())
                self._stores[session_id] = store
                while len(self._stores) > self.max_sessions:
                    self._stores.popitem(last=False)
            return store

    def drop(self, session_id: str | None) -> None:
        """Discard a session's store (e.g. when the browser tab disconnects)."""
        if session_id:
            with self._lock:
                self._stores.pop(session_id, None)
