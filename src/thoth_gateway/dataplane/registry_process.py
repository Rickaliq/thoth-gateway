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
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import httpx

from thoth_gateway.dataplane.registry_safety import (
    RegistryError,
    _infer_gpu_target_from_spec,
)
from thoth_gateway.dataplane.registry_telemetry import _loading_progress, redact_runtime_env
from thoth_gateway.dataplane.ring import EventRing
from thoth_gateway.runtime.launch_spec import LaunchSpec, launch_device_target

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


@dataclass
class Generation:
    model_id: str
    revision: str
    port: int
    process: subprocess.Popen[str]
    engine_id: str = ""
    engine_install_id: str = ""
    created_at: float = field(default_factory=time.time)
    stats_since: float = field(default_factory=time.time)
    ready: bool = False
    loading_progress: float | None = None
    draining: bool = False
    inflight: int = 0
    request_count: int = 0
    error_count: int = 0
    client_error_count: int = 0
    server_error_count: int = 0
    input_bytes: int = 0
    output_bytes: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    input_tokens_cached: int = 0
    input_tokens_cache_known: int = 0
    confirmed_requests: int = 0
    partial_requests: int = 0
    cache_known_requests: int = 0
    latency_total_ms: float = 0.0
    latency_samples: EventRing[float] = field(default_factory=lambda: EventRing(1000))
    ttft_samples: EventRing[float] = field(default_factory=lambda: EventRing(1000))
    decode_samples: EventRing[float] = field(default_factory=lambda: EventRing(1000))
    # Completion-attributed output increments for explicit rolling windows.
    output_events: deque[tuple[float, int]] = field(default_factory=deque)
    last_used: float = field(default_factory=time.monotonic)
    logs: EventRing[str] = field(default_factory=lambda: EventRing(2000))
    exit_code: int | None = None
    failure_reason: str | None = None
    log_truncated_bytes: int = 0
    # Additive GPU observation: filled by the admission observer once the
    # generation is ready, and by admission itself for the selected devices.
    vram: dict[str, Any] | None = None
    # Opaque VRAM-admission reservation; released on terminate (and at ready
    # observation, when the probe already reflects the loaded model).
    admission_token: Any | None = field(default=None, repr=False)
    lease_expires_at: float | None = None
    lease_owner: str | None = None
    always_resident: bool = False
    ttl_seconds: float | None = None
    health_path: str | None = None
    is_rocm: bool = False
    gpu_cooldown_key: str | None = None
    vram_used_paths: list[str] = field(default_factory=list)
    vram_baseline_mib: int | None = None
    launched_argv: list[str] = field(default_factory=list)
    launched_env: dict[str, str] = field(default_factory=dict)
    launched_env_unset: list[str] = field(default_factory=list)
    config_sha256: str = ""
    hardware_id: str = ""
    canonical_role_id: str = ""
    device: str = ""
    sampling_defaults: dict[str, Any] = field(default_factory=dict)
    thinking_defaults: dict[str, Any] = field(default_factory=dict)
    _partial_log: dict[str, int] = field(default_factory=dict, repr=False)
    _terminated: bool = False
    _terminate_lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)
    _watch_task: asyncio.Task | None = field(default=None, repr=False)
    _drained: asyncio.Event = field(default_factory=asyncio.Event, repr=False)
    _log_tasks: list[asyncio.Task[None]] = field(default_factory=list, repr=False)

    @property
    def upstream(self) -> str:
        return f"http://127.0.0.1:{self.port}"


def remove_failed_generation(
    failed: dict[str, Generation],
    active: Mapping[str, Generation],
    starting: Mapping[str, Generation],
    generations: dict[int, Generation],
    model_id: str,
) -> bool:
    """Forget a terminal failed generation and reset the status it contributed."""
    generation = failed.get(model_id)
    if generation is None:
        return False
    if generation.process.poll() is None:
        return False
    if active.get(model_id) is generation or starting.get(model_id) is generation:
        return False
    failed.pop(model_id, None)
    generations.pop(generation.process.pid, None)
    generation.failure_reason = None
    generation.exit_code = None
    generation.ready = False
    generation.loading_progress = None
    generation.draining = False
    generation._terminated = True
    generation.log_truncated_bytes = 0
    generation.logs.clear()
    generation._partial_log.clear()
    return True


async def resolve_launch_spec(
    model_id: str,
    spec_overrides: Mapping[str, dict[str, Any]],
    launch_factory: Callable[[str], Any],
) -> tuple[LaunchSpec, str, str | None]:
    """Resolve a LaunchSpec from an override document or the launch factory."""
    override = spec_overrides.get(model_id)
    override_doc = override.get("launch_spec") if isinstance(override, dict) else None
    if isinstance(override_doc, dict) and override_doc.get("executable"):
        spec = LaunchSpec.from_document(override_doc)
        revision = str((override or {}).get("config_sha256") or "override")
        spec.config_sha256 = str((override or {}).get("config_sha256") or "")
        if override_doc.get("hardware_id") and not getattr(spec, "hardware_id", ""):
            spec.hardware_id = str(override_doc.get("hardware_id") or "")
        if override_doc.get("canonical_role_id") and not getattr(spec, "canonical_role_id", ""):
            spec.canonical_role_id = str(override_doc.get("canonical_role_id") or "")
        spec.sampling_defaults = dict((override or {}).get("sampling_defaults") or override_doc.get("sampling_defaults") or {})
        spec.thinking_defaults = dict((override or {}).get("thinking_defaults") or override_doc.get("thinking_defaults") or {})
        return spec, revision, None
    return await launch_factory(model_id)


def prepare_spawn_argv_env(
    spec: LaunchSpec,
    port: int,
    artifact_dir: str | None,
) -> tuple[list[str], dict[str, str]]:
    """Resolve launch argv placeholders and merge environment overrides."""
    argv = [_resolve_arg(item, port, artifact_dir) for item in spec.argv]
    env = dict(os.environ)
    env.update({key: str(value) for key, value in spec.env.set.items()})
    for key in spec.env.unset:
        env.pop(key, None)
    return argv, env


def build_spawned_generation(
    spec: LaunchSpec,
    revision: str,
    port: int,
    process: subprocess.Popen[str],
    argv: list[str],
    *,
    target: Any | None = None,
    admission_token: Any | None = None,
    is_resident: bool = False,
    ttl_seconds: float | None = None,
    vram_used_paths: list[str] | None = None,
    vram_baseline_mib: int | None = None,
) -> Generation:
    """Construct a Generation record for a newly spawned engine process."""
    resolved_target = target if target is not None else launch_device_target(spec)
    resolved_device = (
        resolved_target.device_arg
        or _infer_gpu_target_from_spec(spec)
        or (
            f"{resolved_target.vendor}:{','.join(resolved_target.tokens)}"
            if resolved_target.vendor and resolved_target.tokens
            else (resolved_target.vendor or resolved_target.backend)
        )
    )
    return Generation(
        spec.model_id,
        revision,
        port,
        process,
        spec.engine_id,
        engine_install_id=getattr(spec, "engine_install_id", "") or "",
        admission_token=admission_token,
        always_resident=is_resident,
        ttl_seconds=ttl_seconds,
        health_path=getattr(spec, "health_path", None) or None,
        is_rocm=resolved_target.is_rocm,
        gpu_cooldown_key=resolved_target.vendor if resolved_target.vendor in ("amd", "nvidia") else None,
        vram_used_paths=list(vram_used_paths or []),
        vram_baseline_mib=vram_baseline_mib,
        launched_argv=[str(spec.executable), *[str(a) for a in argv]],
        launched_env=redact_runtime_env(
            spec.env.set if spec.env and isinstance(spec.env.set, Mapping) else {}
        ),
        launched_env_unset=list(spec.env.unset if spec.env and spec.env.unset else ()),
        config_sha256=str(
            getattr(spec, "config_sha256", "")
            or (revision if revision not in ("manifest", "override") else "")
        ),
        hardware_id=str(getattr(spec, "hardware_id", "") or ""),
        canonical_role_id=str(getattr(spec, "canonical_role_id", "") or ""),
        device=str(resolved_device or ""),
        sampling_defaults=dict(getattr(spec, "sampling_defaults", None) or {}),
        thinking_defaults=dict(getattr(spec, "thinking_defaults", None) or {}),
    )


async def terminate_and_cleanup_generation(
    generation: Generation,
    *,
    killpg_fn: Callable[[int, int], Any],
    is_closed: Callable[[], bool],
    inspect_fault_fn: Callable[[Generation], Any],
    wait_vram_settled_fn: Callable[[Generation], Any],
    generations: dict[int, Generation],
    lease_store: Any | None,
    starting: dict[str, Generation],
    active: dict[str, Generation],
    release_admission_fn: Callable[[Any | None], None],
    emit_fn: Callable[[str, Generation], None],
) -> None:
    """Terminate *generation*'s process group, join tasks, settle VRAM, and release state."""
    async with generation._terminate_lock:
        if generation._terminated:
            return
        process = generation.process
        await terminate_process_group(process, killpg_fn=killpg_fn)
        generation.exit_code = process.returncode
        generation._terminated = True
        generation.ready = False
        if generation._log_tasks:
            await asyncio.wait(generation._log_tasks, timeout=0.1)
        for task in generation._log_tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*generation._log_tasks, return_exceptions=True)
        watch = generation._watch_task
        if watch and watch is not asyncio.current_task() and not watch.done():
            watch.cancel()
            await asyncio.gather(watch, return_exceptions=True)
        if not generation.draining and not is_closed():
            inspect_fault_fn(generation)
        if generation.is_rocm:
            await wait_vram_settled_fn(generation)
        generations.pop(process.pid, None)
        if lease_store is not None:
            lease_store.remove_lease(process.pid)
        if starting.get(generation.model_id) is generation:
            starting.pop(generation.model_id, None)
        if active.get(generation.model_id) is generation:
            active.pop(generation.model_id, None)
        release_admission_fn(generation.admission_token)
        generation.admission_token = None
        emit_fn("failed" if generation.failure_reason else "stopped", generation)


async def watch_generation_exit(
    generation: Generation,
    *,
    is_closed: Callable[[], bool],
    inspect_fault_fn: Callable[..., Any],
    remember_failure_fn: Callable[[Generation], None],
    active: dict[str, Generation],
    emit_fn: Callable[[str, Generation], None],
    terminate_fn: Callable[[Generation], Any],
) -> None:
    """Monitor a generation process and trigger fault handling on unexpected exit."""
    while generation.process.poll() is None:
        await asyncio.sleep(0.05)
    generation.exit_code = generation.process.returncode
    if not generation.draining and not is_closed():
        generation.failure_reason = f"Engine exited unexpectedly (code {generation.exit_code})"
        inspect_fault_fn(generation, hint=generation.failure_reason)
        remember_failure_fn(generation)
        if active.get(generation.model_id) is generation:
            active.pop(generation.model_id, None)
        emit_fn("exited", generation)
        await terminate_fn(generation)


async def drain_and_stop_generation(
    generation: Generation,
    *,
    drain_timeout: float,
    emit_fn: Callable[[str, Generation], None],
    terminate_fn: Callable[[Generation], Any],
) -> None:
    """Wait for inflight requests to drain (up to *drain_timeout*) and then terminate."""
    if generation.inflight:
        generation._drained.clear()
        try:
            await asyncio.wait_for(generation._drained.wait(), drain_timeout)
        except asyncio.TimeoutError:
            emit_fn("drain_timeout", generation)
    await terminate_fn(generation)


def cancel_and_remember_failed(
    generation: Generation,
    exc: BaseException,
    *,
    inspect_fault_fn: Callable[..., Any],
    remember_failure_fn: Callable[[Generation], None],
    starting: dict[str, Generation],
    model_id: str,
) -> None:
    """Record startup failure or mark cancelled startup draining and remove from starting."""
    if not isinstance(exc, asyncio.CancelledError):
        generation.failure_reason = str(exc)[:512] or type(exc).__name__
        inspect_fault_fn(generation, hint=generation.failure_reason)
        remember_failure_fn(generation)
    else:
        generation.draining = True
    starting.pop(model_id, None)


def _make_pdeathsig_preexec(parent_pid: int) -> Callable[[], None] | None:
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


def _resolve_arg(item: object, port: int, artifact_dir: str | None) -> str:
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
    preexec_fn: Callable[[], None] | None,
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
    emit_fn: Callable[[str, Any], None] | None = None,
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
