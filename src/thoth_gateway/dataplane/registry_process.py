"""Subprocess spawn, log pumping, readiness probing, and teardown helpers."""

from __future__ import annotations

import asyncio
import codecs
import ctypes
import os
import signal
import socket
import subprocess
import sys
import time
from typing import Any, Callable, Mapping, Optional

import httpx

from thoth_gateway.dataplane.registry_safety import RegistryError
from thoth_gateway.dataplane.registry_telemetry import _loading_progress
from thoth_gateway.runtime.launch_spec import LaunchSpec

_PR_SET_PDEATHSIG = 1
_LIBC = None
if sys.platform.startswith("linux"):
    try:
        _LIBC = ctypes.CDLL(None)
    except OSError:
        _LIBC = None

# Engines explicitly known to expose no /health route. For these only, a
# persistent 404 on /health falls back to probing "/" for liveness. Every
# engine Studio ships (llama.cpp family, vllm, sglang, lmdeploy, audio.cpp)
# serves /health that reports load completion, so this set is deliberately
# minimal; add an engine id only after verifying it has no health endpoint.
ENGINES_WITHOUT_HEALTH_ROUTE: frozenset[str] = frozenset({"koboldcpp"})


def _make_pdeathsig_preexec(parent_pid: int) -> Optional[Callable[[], None]]:
    """Return a preexec_fn that delivers SIGTERM to the child if the parent dies."""
    libc = _LIBC
    if libc is None:
        return None

    def _set_pdeathsig() -> None:
        try:
            libc.prctl(_PR_SET_PDEATHSIG, signal.SIGTERM, 0, 0, 0)
        except Exception:
            return
        if os.getppid() != parent_pid:
            os.kill(os.getpid(), signal.SIGTERM)

    return _set_pdeathsig


def _free_loopback_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _resolve_arg(item: object, port: int, artifact_dir: Optional[str]) -> str:
    if isinstance(item, str):
        return item
    if isinstance(item, Mapping) and item.get("runtime") == "port":
        return str(port)
    if isinstance(item, Mapping) and item.get("runtime") == "loopback_addr":
        return f"127.0.0.1:{port}"
    if isinstance(item, Mapping) and item.get("artifact") and artifact_dir:
        name = str(item["artifact"])
        candidate = os.path.realpath(os.path.join(artifact_dir, name))
        root = os.path.realpath(artifact_dir)
        if candidate != root and not candidate.startswith(root + os.sep):
            raise RegistryError("artifact path escapes generation")
        return candidate
    raise RegistryError(f"unsupported launch argument: {item!r}")


def spawn_engine_process(
    spec: LaunchSpec,
    argv: list[str],
    env: dict[str, str],
    *,
    popen_fn: Callable[..., subprocess.Popen[str]],
    preexec_fn: Optional[Callable[[], None]],
) -> subprocess.Popen[str]:
    """Spawn an engine subprocess using the caller-provided Popen binding."""
    return popen_fn(
        [spec.executable, *argv],
        cwd=spec.cwd or None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        start_new_session=True,
        preexec_fn=preexec_fn,
    )


async def wait_engine_ready(generation: Any, *, readiness_timeout: float) -> None:
    """Wait until the engine reports healthy on its readiness probe path."""
    # Only a success status on the engine's /health proves model weights
    # finished loading. A 401/404/503 there means still initializing and
    # must keep us waiting — never route early. "/" is not a readiness
    # signal for any engine (WebUIs and redirects can answer long before
    # the model loads), so it is only used as a fallback for engine ids
    # explicitly known to lack /health entirely.
    declarative_health_path = str(getattr(generation, "health_path", "") or "").strip()
    if declarative_health_path and not declarative_health_path.startswith("/"):
        declarative_health_path = "/" + declarative_health_path
    allow_models_fallback = (
        str(generation.engine_id or "").strip().lower() in ENGINES_WITHOUT_HEALTH_ROUTE
        or "koboldcpp" in str(getattr(generation, "engine_install_id", "") or "").lower()
    )
    probe_path = declarative_health_path or ("/v1/models" if allow_models_fallback else "/health")
    deadline = time.monotonic() + readiness_timeout
    consecutive_missing = 0
    async with httpx.AsyncClient(timeout=1.0) as client:
        while time.monotonic() < deadline:
            code = generation.process.poll()
            if code is not None:
                tail = "\n".join(generation.logs.values()[-20:])
                raise RegistryError(f"engine exited with status {code}\n{tail}")
            try:
                response = await client.get(generation.upstream + probe_path)
            except httpx.HTTPError:
                consecutive_missing = 0
                await asyncio.sleep(0.1)
                continue
            if 200 <= response.status_code < 300:
                return
            if allow_models_fallback and response.status_code == 404:
                consecutive_missing += 1
                if consecutive_missing % 10 == 1:
                    try:
                        root = await client.get(generation.upstream + "/")
                    except httpx.HTTPError:
                        root = None
                    if root is not None and root.status_code < 300:
                        return
            else:
                consecutive_missing = 0
            await asyncio.sleep(0.1)
    raise RegistryError(f"engine readiness timed out after {readiness_timeout:g}s")


def record_log_line(
    generation: Any,
    label: str,
    line: str,
    *,
    partial: bool = False,
    commit: bool = True,
    emit_fn: Optional[Callable[[str, Any], None]] = None,
) -> None:
    clean = line.rstrip()
    if partial and not clean:
        if commit:
            generation._partial_log.pop(label, None)
        return
    prefixed = f"{label}: {clean}"
    if partial:
        sequence = generation._partial_log.get(label)
        if sequence is not None and generation.logs.last_sequence == sequence:
            generation.logs.replace_last(prefixed)
        else:
            item = generation.logs.append(prefixed)
            generation._partial_log[label] = item.sequence
        if commit:
            generation._partial_log.pop(label, None)
    else:
        generation.logs.append(prefixed)
        generation._partial_log.pop(label, None)
    progress = _loading_progress(clean)
    if progress is not None and progress != generation.loading_progress:
        generation.loading_progress = progress
        if emit_fn is not None:
            emit_fn("loading_progress", generation)


async def pump_pipe_stream(
    stream: Any,
    generation: Any,
    label: str,
    *,
    log_line_fn: Callable[..., None],
) -> None:
    """Drain bounded pipe chunks without occupying an executor worker.

    Both ``\\n`` and ``\\r`` terminate a write. A bare carriage return is a
    terminal redraw (progress bars, load percentages), so it replaces the
    previous line in place instead of appending a new one.
    """
    reader = asyncio.StreamReader(limit=65536)
    protocol = asyncio.StreamReaderProtocol(reader)
    transport = None
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    pending = ""
    inline = False

    def deliver(text: str, *, partial: bool, commit: bool = True) -> None:
        if len(text) > 8192:
            generation.log_truncated_bytes += len(text) - 8192
            text = text[:8192]
        log_line_fn(generation, label, text, partial=partial, commit=commit)

    try:
        transport, _ = await asyncio.get_running_loop().connect_read_pipe(
            lambda: protocol, stream
        )
        while True:
            chunk = await reader.read(16384)
            text = decoder.decode(chunk, final=not chunk)
            pending += text
            while pending:
                newline = pending.find("\n")
                carriage = pending.find("\r")
                if newline == -1 and carriage == -1:
                    break
                if carriage != -1 and (newline == -1 or carriage < newline):
                    line = pending[:carriage]
                    if carriage + 1 < len(pending) and pending[carriage + 1] == "\n":
                        pending = pending[carriage + 2 :]
                        deliver(line, partial=inline, commit=True)
                        inline = False
                    else:
                        pending = pending[carriage + 1 :]
                        if line:
                            deliver(line, partial=True, commit=False)
                        inline = True
                else:
                    line = pending[:newline]
                    pending = pending[newline + 1 :]
                    deliver(line, partial=inline, commit=True)
                    inline = False
            if len(pending) > 8192:
                generation.log_truncated_bytes += len(pending) - 8192
                pending = pending[-8192:]
            if not chunk:
                if pending:
                    deliver(pending, partial=inline, commit=True)
                return
    finally:
        if transport:
            transport.close()


async def terminate_process_group(
    process: subprocess.Popen[str],
    *,
    killpg_fn: Callable[[int, int], Any],
    term_timeout: float = 5.0,
    pg_timeout: float = 5.0,
) -> None:
    """Terminate an engine process group and wait for descendants to exit."""
    # Like llama-swap's Unix runtime, signal the process group and cap
    # shutdown even when descendants retain stdout/stderr pipes.
    try:
        killpg_fn(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    deadline = time.monotonic() + term_timeout
    while process.poll() is None and time.monotonic() < deadline:
        await asyncio.sleep(0.02)
    try:
        # Also clean descendants after a wrapper/root exited first.
        killpg_fn(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    while process.poll() is None:
        await asyncio.sleep(0.01)
    # Ensure all descendants in the process group are gone before
    # releasing VRAM reservations or spawning the next engine.
    pg_deadline = time.monotonic() + pg_timeout
    while time.monotonic() < pg_deadline:
        try:
            killpg_fn(process.pid, 0)
        except (ProcessLookupError, PermissionError, OSError):
            break
        await asyncio.sleep(0.05)
