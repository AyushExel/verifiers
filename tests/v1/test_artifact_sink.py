"""Unit tests for the Lance artifact sink (`VF_ARTIFACT_SINK`).

Exercise the sink through the public `collect`/`restore` surface with a fake
runtime, so what is asserted is the contract call sites rely on: same keys,
same restore behavior, only the payload residency changes.
"""

import hashlib
import io
import tarfile
from types import SimpleNamespace

import pytest

pytest.importorskip("lance")

from verifiers.v1.runtimes.base import ProgramResult
from verifiers.v1.utils import artifact_sink
from verifiers.v1.utils.artifacts import (
    Artifact,
    ArtifactRef,
    collect,
    restore,
)


def tar_bytes(name: str, payload: bytes) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        info = tarfile.TarInfo(name)
        info.size = len(payload)
        tar.addfile(info, io.BytesIO(payload))
    return buf.getvalue()


class FakeRuntime:
    """Answers exactly the shell traffic `collect`/`restore` produce.

    `sources` maps existing paths to the tar archive the box would produce for
    them; anything else reads as absent. Writes and commands are recorded for
    the restore-side assertions.
    """

    def __init__(self, sources: dict[str, bytes] | None = None):
        self.sources = sources or {}
        self.config = SimpleNamespace(workdir="/work", type="docker")
        self.files: dict[str, bytes] = {}
        self.commands: list[str] = []
        self._pending: dict[str, bytes] = {}

    async def run(self, argv: list[str], env: dict) -> ProgramResult:
        command = argv[-1]
        self.commands.append(command)
        if command.startswith("test -e"):
            source = command.split("'")[1] if "'" in command else command.split()[2]
            ok = source in self.sources
            return ProgramResult(exit_code=0 if ok else 1, stdout="", stderr="")
        if command.startswith("tar -cf"):
            path = command.split()[2].strip("'")
            source = "/" + command.rsplit("-- ", 1)[1].strip("'")
            self._pending[path] = self.sources[source]
            return ProgramResult(exit_code=0, stdout="", stderr="")
        if command.startswith("wc -c"):
            path = command.split("< ", 1)[1].strip("'")
            size = len(self._pending[path])
            return ProgramResult(exit_code=0, stdout=str(size), stderr="")
        return ProgramResult(exit_code=0, stdout="", stderr="")

    async def read(self, path: str, max_bytes: int | None = None) -> bytes:
        return self._pending[path]

    async def write(self, path: str, data: bytes) -> None:
        self.files[path] = data


@pytest.fixture
def sink_uri(tmp_path, monkeypatch):
    uri = str(tmp_path / "artifacts.lance")
    monkeypatch.setenv("VF_ARTIFACT_SINK", uri)
    artifact_sink._SINKS.clear()
    yield uri
    artifact_sink._SINKS.clear()


async def test_collect_returns_refs_not_bytes(sink_uri):
    archive = tar_bytes("app/out.txt", b"answer: 42\n")
    runtime = FakeRuntime({"/app/out.txt": archive})
    collected = await collect(
        runtime, [Artifact(source="/app/out.txt")], trace_id="trace-1"
    )

    assert set(collected) == {"/logs/artifacts", "/app/out.txt"}
    assert collected["/logs/artifacts"] is None  # optional sweep, absent
    ref = collected["/app/out.txt"]
    assert isinstance(ref, ArtifactRef)
    assert ref.sink_uri == sink_uri
    assert ref.size_bytes == len(archive)
    assert ref.sha256 == hashlib.sha256(archive).hexdigest()
    # The payload is not in rollout state in any form.
    assert not any(isinstance(v, bytes) for v in collected.values())


async def test_restore_resolves_refs_to_original_bytes(sink_uri):
    archive = tar_bytes("app/out.txt", b"answer: 42\n")
    agent_box = FakeRuntime({"/app/out.txt": archive})
    collected = await collect(agent_box, [Artifact(source="/app/out.txt")])

    grading_box = FakeRuntime()
    await restore(grading_box, collected)

    # Exactly the collected archive crossed into the grading box, and the
    # standard clear + extract commands ran around it.
    assert list(grading_box.files.values()) == [archive]
    assert any(c.startswith("rm -rf -- ") for c in grading_box.commands)
    assert any(c.startswith("tar -xf") for c in grading_box.commands)


async def test_restore_works_without_env_var(sink_uri, monkeypatch):
    """Grading may run where `VF_ARTIFACT_SINK` is unset; the ref suffices."""
    archive = tar_bytes("app/out.txt", b"payload")
    collected = await collect(
        FakeRuntime({"/app/out.txt": archive}), [Artifact(source="/app/out.txt")]
    )
    monkeypatch.delenv("VF_ARTIFACT_SINK")

    grading_box = FakeRuntime()
    await restore(grading_box, collected)
    assert list(grading_box.files.values()) == [archive]


async def test_manifest_survives_the_run(sink_uri):
    small = tar_bytes("a.txt", b"a")
    big = tar_bytes("b.txt", b"b" * 100_000)
    await collect(
        FakeRuntime({"/app/a.txt": small}),
        [Artifact(source="/app/a.txt")],
        trace_id="t-a",
    )
    await collect(
        FakeRuntime({"/app/b.txt": big}),
        [Artifact(source="/app/b.txt")],
        trace_id="t-b",
    )

    manifest = artifact_sink.sink_at(sink_uri).manifest(filter="status = 'collected'")
    by_trace = {row["trace_id"]: row for row in manifest.to_pylist()}
    assert by_trace["t-a"]["source"] == "/app/a.txt"
    assert by_trace["t-b"]["size_bytes"] == len(big)
    # Missing optional sweeps are recorded too, once per collection.
    missing = artifact_sink.sink_at(sink_uri).manifest(filter="status = 'missing'")
    assert missing.num_rows == 2


async def test_corrupted_payload_refuses_to_grade(sink_uri):
    archive = tar_bytes("app/out.txt", b"payload")
    collected = await collect(
        FakeRuntime({"/app/out.txt": archive}), [Artifact(source="/app/out.txt")]
    )
    ref = collected["/app/out.txt"]
    tampered = ref.model_copy(update={"sha256": "0" * 64})
    with pytest.raises(RuntimeError, match="sha256"):
        await restore(FakeRuntime(), {"/app/out.txt": tampered})


async def test_no_sink_keeps_bytes_in_state(monkeypatch):
    """Without `VF_ARTIFACT_SINK`, behavior is byte-identical to before."""
    monkeypatch.delenv("VF_ARTIFACT_SINK", raising=False)
    archive = tar_bytes("app/out.txt", b"answer: 42\n")
    collected = await collect(
        FakeRuntime({"/app/out.txt": archive}), [Artifact(source="/app/out.txt")]
    )
    assert collected["/app/out.txt"] == archive
