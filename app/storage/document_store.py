# Persistent, document-aware corpus store.
#
# This is the source of truth for every chunk that has been ingested. BM25 is
# rebuilt from it, citations are verified against it, and parent chunks are
# looked up in it. It fixes the v1 bug where ``all_chunks = new_chunks`` wiped
# the BM25 corpus on every upload and lost it on every restart.
#
# Storage format (``data/processed``):
#     registry.json  – documents + monotonically increasing ``corpus_version``
#     chunks.jsonl   – one Chunk per line
#     parents.jsonl  – one ParentChunk per line
#
# Writes are atomic (temp file + ``os.replace``). Other processes pick up
# changes through ``reload_if_changed`` (registry mtime check). The full-file
# rewrite is fine up to tens of thousands of chunks; beyond that move this to
# SQLite/Postgres behind the same interface.

from __future__ import annotations

import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Iterable

from app.ingestion.metadata import Chunk, DocumentRecord, ParentChunk


def _atomic_write(path: Path, data: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(data)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


class DocumentStore:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._registry_path = self.root / "registry.json"
        self._chunks_path = self.root / "chunks.jsonl"
        self._parents_path = self.root / "parents.jsonl"
        self._lock = threading.RLock()
        self._documents: dict[str, DocumentRecord] = {}
        self._chunks: dict[str, Chunk] = {}
        self._parents: dict[str, ParentChunk] = {}
        self._corpus_version = 0
        self._seen_mtime: int | None = None
        self._load()

    # persistence
    def _registry_mtime(self) -> int | None:
        try:
            return self._registry_path.stat().st_mtime_ns
        except FileNotFoundError:
            return None

    def _load(self) -> None:
        with self._lock:
            self._documents, self._chunks, self._parents = {}, {}, {}
            self._corpus_version = 0
            if self._registry_path.exists():
                registry = json.loads(self._registry_path.read_text(encoding="utf-8"))
                self._corpus_version = int(registry.get("corpus_version", 0))
                for doc in registry.get("documents", []):
                    record = DocumentRecord.model_validate(doc)
                    self._documents[record.document_id] = record
            if self._chunks_path.exists():
                with self._chunks_path.open(encoding="utf-8") as handle:
                    for line in handle:
                        if line.strip():
                            chunk = Chunk.model_validate_json(line)
                            self._chunks[chunk.chunk_id] = chunk
            if self._parents_path.exists():
                with self._parents_path.open(encoding="utf-8") as handle:
                    for line in handle:
                        if line.strip():
                            parent = ParentChunk.model_validate_json(line)
                            self._parents[parent.parent_chunk_id] = parent
            self._seen_mtime = self._registry_mtime()

    def _persist(self) -> None:
        # chunks/parents first, registry last: the registry mtime is the change signal.
        _atomic_write(
            self._chunks_path,
            "".join(chunk.model_dump_json() + "\n" for chunk in self._chunks.values()),
        )
        _atomic_write(
            self._parents_path,
            "".join(parent.model_dump_json() + "\n" for parent in self._parents.values()),
        )
        registry = {
            "corpus_version": self._corpus_version,
            "documents": [doc.model_dump() for doc in self._documents.values()],
        }
        _atomic_write(self._registry_path, json.dumps(registry, indent=2))
        self._seen_mtime = self._registry_mtime()

    def reload_if_changed(self) -> bool:
        # Reload when another process changed the store. Returns True if reloaded.
        with self._lock:
            mtime = self._registry_mtime()
            if mtime != self._seen_mtime:
                self._load()
                return True
            return False

    # mutations
    def add_document(
        self,
        record: DocumentRecord,
        chunks: Iterable[Chunk],
        parents: Iterable[ParentChunk] = (),
    ) -> None:
        with self._lock:
            if record.document_id in self._documents:
                self._remove_unlocked(record.document_id)
            self._documents[record.document_id] = record
            for chunk in chunks:
                self._chunks[chunk.chunk_id] = chunk
            for parent in parents:
                self._parents[parent.parent_chunk_id] = parent
            self._corpus_version += 1
            self._persist()

    def add_chunks(self, document_id: str, chunks: Iterable[Chunk]) -> None:
        # Append chunks (e.g. image descriptions) to an existing document.
        with self._lock:
            record = self._documents.get(document_id)
            if record is None:
                raise KeyError(document_id)
            added = 0
            for chunk in chunks:
                self._chunks[chunk.chunk_id] = chunk
                added += 1
                if chunk.modality == "image":
                    record.image_chunk_count += 1
            record.chunk_count += added
            self._corpus_version += 1
            self._persist()

    def _remove_unlocked(self, document_id: str) -> list[str]:
        removed = [cid for cid, c in self._chunks.items() if c.document_id == document_id]
        for cid in removed:
            del self._chunks[cid]
        for pid in [pid for pid, p in self._parents.items() if p.document_id == document_id]:
            del self._parents[pid]
        self._documents.pop(document_id, None)
        return removed

    def remove_document(self, document_id: str) -> list[str]:
        # Delete a document; returns the chunk ids so the vector store can delete them too.
        with self._lock:
            if document_id not in self._documents:
                return []
            removed = self._remove_unlocked(document_id)
            self._corpus_version += 1
            self._persist()
            return removed

    # queries
    @property
    def corpus_version(self) -> int:
        return self._corpus_version

    def has_document(self, document_id: str) -> bool:
        return document_id in self._documents

    def get_document(self, document_id: str) -> DocumentRecord | None:
        return self._documents.get(document_id)

    def list_documents(self, owner: str | None = None) -> list[DocumentRecord]:
        # All documents, or only those uploaded by ``owner`` (tenant isolation).
        with self._lock:
            docs = [d for d in self._documents.values() if owner is None or d.owner == owner]
            return sorted(docs, key=lambda d: d.created_at)

    def is_owned_by(self, document_id: str, owner: str) -> bool:
        record = self._documents.get(document_id)
        return record is not None and record.owner == owner

    def document_ids_for(self, owner: str) -> list[str]:
        return [d.document_id for d in self.list_documents(owner)]

    def visible_documents(self, owner: str, shared_owner: str | None = None) -> list[DocumentRecord]:
        # ``owner``'s documents plus, when given, the read-only documents of ``shared_owner``.
        with self._lock:
            docs = [d for d in self._documents.values() if d.owner == owner or (shared_owner and d.owner == shared_owner)]
            return sorted(docs, key=lambda d: d.created_at)

    def is_visible_to(self, document_id: str, owner: str, shared_owner: str | None = None) -> bool:
        record = self._documents.get(document_id)
        return record is not None and (record.owner == owner or bool(shared_owner and record.owner == shared_owner))

    def get_chunk(self, chunk_id: str) -> Chunk | None:
        return self._chunks.get(chunk_id)

    def get_chunks(self, chunk_ids: Iterable[str]) -> list[Chunk]:
        return [self._chunks[cid] for cid in chunk_ids if cid in self._chunks]

    def get_parent(self, parent_chunk_id: str) -> ParentChunk | None:
        return self._parents.get(parent_chunk_id)

    def all_chunks(self, document_ids: Iterable[str] | None = None) -> list[Chunk]:
        with self._lock:
            chunks = list(self._chunks.values())
        if document_ids is not None:
            wanted = set(document_ids)
            chunks = [c for c in chunks if c.document_id in wanted]
        return sorted(chunks, key=lambda c: (c.document_id, c.chunk_index))

    def __len__(self) -> int:
        return len(self._chunks)
