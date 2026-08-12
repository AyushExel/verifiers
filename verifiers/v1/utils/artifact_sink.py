"""Durable, queryable storage for collected artifacts.

`collect()` normally returns raw tar archives that sit in `Trace.state.artifacts`
— host memory, per in-flight rollout, discarded with the trace — until a grading
box restores them. Pointing `VF_ARTIFACT_SINK` at a Lance dataset URI (a local
path or an object-store URI) changes the residency, not the flow: `collect()`
streams every archive into the sink and leaves a fixed-size `ArtifactRef` in
rollout state, and `restore()` resolves refs back to bytes one artifact at a
time. After the run the sink still holds the manifest (status, size, sha256,
timestamps) and the payloads, queryable and lazily readable with no live trace
objects required.

The payload column uses Lance's blob encoding: scans over the manifest never
touch archive bytes, and a single archive reads back as a lazy file handle.
Concurrent rollouts append freely — Lance appends commit optimistically and
never conflict with each other.

Requires the `lance` extra (`pip install verifiers[lance]`); the import is
deferred so the module stays importable without it.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import time
import uuid

from verifiers.v1.utils.artifacts import ArtifactRef

_SINKS: dict[str, LanceArtifactSink] = {}


def default_sink() -> LanceArtifactSink | None:
    """The sink named by `VF_ARTIFACT_SINK`, or None when unset (bytes-in-state)."""
    uri = os.environ.get("VF_ARTIFACT_SINK")
    if not uri:
        return None
    return sink_at(uri)


def sink_at(uri: str) -> LanceArtifactSink:
    """One sink instance per URI: Lance caches dataset metadata per handle, and
    restore must be able to open a sink from a ref alone (the grading side may
    not have `VF_ARTIFACT_SINK` in its environment)."""
    if uri not in _SINKS:
        _SINKS[uri] = LanceArtifactSink(uri)
    return _SINKS[uri]


class LanceArtifactSink:
    """A Lance dataset of collected artifacts, keyed (collection_id, source)."""

    def __init__(self, uri: str):
        self.uri = uri
        self._gate: asyncio.Semaphore | None = None
        self._ds = None  # cached handle; reopened when a ref outruns it

    def _store_gate(self) -> asyncio.Semaphore:
        # Building the Arrow table + committing copies the payload once; a burst
        # of finishing rollouts would multiply that by its concurrency. The gate
        # bounds the transient to gate x payload while overlapping IO
        # (VF_ARTIFACT_SINK_CONCURRENCY to tune).
        if self._gate is None:
            self._gate = asyncio.Semaphore(
                int(os.environ.get("VF_ARTIFACT_SINK_CONCURRENCY", "4"))
            )
        return self._gate

    def _schema(self):
        import lance
        import pyarrow as pa

        return pa.schema(
            [
                pa.field("collection_id", pa.string()),
                pa.field("trace_id", pa.string()),
                pa.field("source", pa.string()),
                pa.field("status", pa.string()),  # collected | missing
                pa.field("size_bytes", pa.int64()),
                pa.field("sha256", pa.string()),
                pa.field("created_at_ms", pa.int64()),
                lance.blob_field("tar", nullable=True),
            ]
        )

    async def store(
        self,
        collected: dict[str, bytes | None],
        *,
        trace_id: str | None = None,
    ) -> dict[str, ArtifactRef | None]:
        """Append one collection, returning refs shaped like the input mapping.

        A `None` value (an optional source that did not exist) stays `None` for
        the caller — `restore` skips it either way — but still lands a
        `status="missing"` manifest row, so "what did this rollout produce?"
        has one answer instead of two.
        """
        collection_id = uuid.uuid4().hex
        now_ms = int(time.time() * 1000)
        rows = [
            {
                "collection_id": collection_id,
                "trace_id": trace_id or "",
                "source": source,
                "status": "collected" if archive is not None else "missing",
                "size_bytes": len(archive) if archive is not None else 0,
                "sha256": hashlib.sha256(archive).hexdigest()
                if archive is not None
                else "",
                "created_at_ms": now_ms,
                "tar": archive,
            }
            for source, archive in collected.items()
        ]
        async with self._store_gate():
            await asyncio.to_thread(self._append, rows)
        return {
            source: (
                ArtifactRef(
                    source=source,
                    sink_uri=self.uri,
                    collection_id=collection_id,
                    size_bytes=len(archive),
                    sha256=hashlib.sha256(archive).hexdigest(),
                )
                if archive is not None
                else None
            )
            for source, archive in collected.items()
        }

    async def load(self, ref: ArtifactRef) -> bytes:
        """The archive behind `ref`, read lazily — only this artifact's bytes
        leave storage, and only for the duration of the restore."""
        return await asyncio.to_thread(self._load, ref)

    def manifest(self, filter: str | None = None):
        """Manifest columns for every stored artifact (never the payloads)."""
        import lance

        ds = lance.dataset(self.uri)
        columns = [
            "collection_id",
            "trace_id",
            "source",
            "status",
            "size_bytes",
            "sha256",
            "created_at_ms",
        ]
        return ds.to_table(columns=columns, filter=filter)

    def _append(self, rows: list[dict]) -> None:
        import lance
        import pyarrow as pa

        schema = self._schema()
        table = pa.table(
            {
                **{
                    name: [row[name] for row in rows]
                    for name in (
                        "collection_id",
                        "trace_id",
                        "source",
                        "status",
                        "size_bytes",
                        "sha256",
                        "created_at_ms",
                    )
                },
                "tar": lance.blob_array([row["tar"] for row in rows]),
            },
            schema=schema,
        )
        if not os.path.exists(self.uri):
            try:
                # Blob columns need format 2.2; the default is still 2.1.
                self._ds = lance.write_dataset(
                    table, self.uri, data_storage_version="2.2"
                )
                return
            except (OSError, ValueError):
                pass  # another rollout created it first; fall through to append
        self._ds = lance.write_dataset(table, self.uri, mode="append")

    def _load(self, ref: ArtifactRef) -> bytes:
        import lance

        source = ref.source.replace("'", "''")  # sources are paths; quote for SQL
        filter = f"collection_id = '{ref.collection_id}' AND source = '{source}'"
        # Serve from the cached handle (appends only ever add rows); a miss
        # means the ref outran it — reopen at latest exactly once.
        ds = self._ds if self._ds is not None else lance.dataset(self.uri)
        hit = ds.to_table(columns=[], filter=filter, with_row_id=True)
        if hit.num_rows == 0:
            ds = self._ds = lance.dataset(self.uri)
            hit = ds.to_table(columns=[], filter=filter, with_row_id=True)
        if hit.num_rows == 0:
            raise KeyError(
                f"artifact {ref.source!r} (collection {ref.collection_id}) "
                f"not found in sink {self.uri!r}"
            )
        blob = ds.take_blobs("tar", ids=[hit.column("_rowid")[0].as_py()])[0]
        with blob as f:
            data = f.read()
        digest = hashlib.sha256(data).hexdigest()
        if digest != ref.sha256:
            raise RuntimeError(
                f"artifact {ref.source!r} read back with sha256 {digest}, "
                f"expected {ref.sha256}: refusing to grade corrupted state"
            )
        return data
