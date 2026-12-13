"""Crash-safe durable state leases and startup orphan reconciliation for 0-thoth."""
from __future__ import annotations

import json
import logging
import os
import signal
import time
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


def read_proc_start_ticks(pid: int) -> str:
    """Return the kernel start-time ticks from ``/proc/<pid>/stat`` (field 22).

    Returns ``""`` when the process does not exist or ``/proc`` is unavailable.
    Used to prevent PID-reuse false kills during crash reconciliation.
    """
    if pid <= 0:
        return ""
    try:
        raw = Path(f"/proc/{int(pid)}/stat").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    rparen = raw.rfind(")")
    if rparen < 0:
        return ""
    rest = raw[rparen + 1 :].strip().split()
    # Field 22 (starttime) is index 19 after the closing ')' of comm.
    if len(rest) <= 19:
        return ""
    return rest[19]


def pid_alive(pid: int) -> bool:
    """Return True if *pid* is currently alive and not a zombie."""
    if pid <= 0:
        return False
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        raw = Path(f"/proc/{int(pid)}/stat").read_text(encoding="utf-8", errors="replace")
        rparen = raw.rfind(")")
        if rparen >= 0:
            rest = raw[rparen + 1 :].strip().split()
            if rest and rest[0] == "Z":
                return False
    except OSError:
        pass
    return True


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    data = json.dumps(payload, sort_keys=True, indent=2) + "\n"
    fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        os.write(fd, data.encode("utf-8"))
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp_path, path)


def _kill_process_group(pgid: int, grace_s: float = 2.0) -> None:
    if pgid <= 0:
        return
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    except PermissionError:
        return
    deadline = time.monotonic() + max(0.1, grace_s)
    while time.monotonic() < deadline:
        if not pid_alive(pgid):
            return
        time.sleep(0.05)
    try:
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


class StateLeaseStore:
    """Durable file-backed lease registry for spawned engine process groups."""

    def __init__(self, state_dir: str | Path) -> None:
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)

    def _lease_path(self, pid: int) -> Path:
        return self.state_dir / f"{int(pid)}.json"

    def write_lease(
        self,
        *,
        model_id: str,
        pid: int,
        pgid: Optional[int] = None,
        start_ticks: Optional[str] = None,
        executable: str = "",
        ttl_seconds: Optional[float] = None,
        owner: str = "thoth",
        gateway_pid: Optional[int] = None,
    ) -> Path:
        now = time.time()
        ticks = start_ticks if start_ticks is not None else read_proc_start_ticks(pid)
        ttl_val = float(ttl_seconds) if ttl_seconds and float(ttl_seconds) > 0 else None
        payload: dict[str, Any] = {
            "model_id": str(model_id),
            "pid": int(pid),
            "pgid": int(pgid if pgid is not None else pid),
            "start_ticks": str(ticks),
            "executable": str(executable),
            "gateway_pid": int(gateway_pid if gateway_pid is not None else os.getpid()),
            "owner": str(owner),
            "created_at": now,
            "updated_at": now,
            "ttl_seconds": ttl_val,
            "expires_at": (now + ttl_val) if ttl_val is not None else None,
        }
        path = self._lease_path(pid)
        _atomic_write_json(path, payload)
        return path

    def update_lease(
        self,
        pid: int,
        *,
        ttl_seconds: Optional[float] = None,
        owner: Optional[str] = None,
        clear_expiry: bool = False,
    ) -> bool:
        path = self._lease_path(pid)
        if not path.exists():
            return False
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        if not isinstance(payload, dict):
            return False
        now = time.time()
        payload["updated_at"] = now
        if owner is not None:
            payload["owner"] = str(owner)
        if clear_expiry:
            payload["ttl_seconds"] = None
            payload["expires_at"] = None
        elif ttl_seconds is not None:
            ttl_val = max(1.0, float(ttl_seconds))
            payload["ttl_seconds"] = ttl_val
            payload["expires_at"] = now + ttl_val
        _atomic_write_json(path, payload)
        return True

    def remove_lease(self, pid: int) -> None:
        try:
            self._lease_path(pid).unlink(missing_ok=True)
        except OSError:
            pass

    def list_leases(self) -> list[dict[str, Any]]:
        if not self.state_dir.is_dir():
            return []
        rows: list[dict[str, Any]] = []
        for path in sorted(self.state_dir.glob("*.json")):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(payload, dict) and "pid" in payload:
                rows.append(payload)
        return rows

    def reconcile_orphans(
        self,
        *,
        current_gateway_pid: Optional[int] = None,
        kill_grace_s: float = 2.0,
        active_pids: Optional[set[int]] = None,
    ) -> list[dict[str, Any]]:
        """Reap any orphaned engine processes left behind by a crashed/restarted gateway."""
        gw_pid = int(current_gateway_pid if current_gateway_pid is not None else os.getpid())
        live_active = active_pids or set()
        actions: list[dict[str, Any]] = []

        for lease in self.list_leases():
            pid = int(lease.get("pid") or 0)
            pgid = int(lease.get("pgid") or pid)
            model_id = str(lease.get("model_id") or "")
            recorded_ticks = str(lease.get("start_ticks") or "")
            recorded_gw = int(lease.get("gateway_pid") or 0)

            if pid in live_active:
                continue

            if pid <= 0 or not pid_alive(pid):
                self.remove_lease(pid)
                actions.append({"pid": pid, "model_id": model_id, "action": "cleaned_dead"})
                continue

            live_ticks = read_proc_start_ticks(pid)
            if recorded_ticks and live_ticks != recorded_ticks:
                self.remove_lease(pid)
                actions.append({"pid": pid, "model_id": model_id, "action": "cleaned_pid_reused"})
                continue

            if recorded_gw != gw_pid:
                logger.warning(
                    "Reaping orphaned engine process pid=%s pgid=%s model=%s from prior gateway_pid=%s",
                    pid,
                    pgid,
                    model_id,
                    recorded_gw,
                )
                _kill_process_group(pgid, grace_s=kill_grace_s)
                self.remove_lease(pid)
                actions.append({"pid": pid, "model_id": model_id, "action": "reaped_orphan"})

        return actions

    def reap_dead_gateway_orphans(self, *, kill_grace_s: float = 2.0) -> list[dict[str, Any]]:
        """Reap any engine processes whose owning ``gateway_pid`` is no longer alive.

        Safe to call from an external watchdog (e.g., 0-inference Companion) while
        ``0-thoth`` may be running, restarting, or stopped: leases belonging to a
        live ``gateway_pid`` are never touched.
        """
        actions: list[dict[str, Any]] = []
        for lease in self.list_leases():
            pid = int(lease.get("pid") or 0)
            pgid = int(lease.get("pgid") or pid)
            model_id = str(lease.get("model_id") or "")
            recorded_ticks = str(lease.get("start_ticks") or "")
            recorded_gw = int(lease.get("gateway_pid") or 0)

            if recorded_gw > 0 and pid_alive(recorded_gw):
                continue

            if pid <= 0 or not pid_alive(pid):
                self.remove_lease(pid)
                actions.append({"pid": pid, "model_id": model_id, "action": "cleaned_dead"})
                continue

            live_ticks = read_proc_start_ticks(pid)
            if recorded_ticks and live_ticks != recorded_ticks:
                self.remove_lease(pid)
                actions.append({"pid": pid, "model_id": model_id, "action": "cleaned_pid_reused"})
                continue

            logger.warning(
                "Watchdog reaping orphaned engine process pid=%s pgid=%s model=%s (dead gateway_pid=%s)",
                pid,
                pgid,
                model_id,
                recorded_gw,
            )
            _kill_process_group(pgid, grace_s=kill_grace_s)
            self.remove_lease(pid)
            actions.append({"pid": pid, "model_id": model_id, "action": "reaped_orphan"})

        return actions
