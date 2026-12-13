"""Tests for crash-safe state leases, PR_SET_PDEATHSIG, and startup/shutdown hooks."""
from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from thoth_gateway.dataplane.registry import ProcessRegistry, _make_pdeathsig_preexec
from thoth_gateway.dataplane.state_lease import (
    StateLeaseStore,
    pid_alive,
    read_proc_start_ticks,
)
from thoth_gateway.runtime.launch_spec import LaunchSpec
from thoth_gateway.server import create_gateway_app


def _wait_dead(pid: int, timeout_s: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if not pid_alive(pid):
            return True
        time.sleep(0.05)
    return not pid_alive(pid)


def test_reconcile_orphans_reaps_detached_process_and_respects_pid_reuse(tmp_path: Path) -> None:
    store = StateLeaseStore(tmp_path)
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        start_new_session=True,
    )
    reused = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        start_new_session=True,
    )
    try:
        ticks = read_proc_start_ticks(child.pid)
        assert ticks
        store.write_lease(
            model_id="orphan-model",
            pid=child.pid,
            pgid=child.pid,
            start_ticks=ticks,
            executable=sys.executable,
            ttl_seconds=900,
            gateway_pid=99999999,
        )
        # Simulate PID reuse: recorded start_ticks does not match live process.
        store.write_lease(
            model_id="reused-pid-model",
            pid=reused.pid,
            pgid=reused.pid,
            start_ticks="wrong-ticks-000",
            executable=sys.executable,
            ttl_seconds=900,
            gateway_pid=99999999,
        )

        actions = store.reconcile_orphans(current_gateway_pid=os.getpid(), kill_grace_s=1.0)
        by_model = {a["model_id"]: a["action"] for a in actions}
        assert by_model["orphan-model"] == "reaped_orphan"
        assert by_model["reused-pid-model"] == "cleaned_pid_reused"

        child.wait(timeout=3)
        assert not pid_alive(child.pid)
        # Reused PID process must NOT be killed!
        assert pid_alive(reused.pid)
        assert store.list_leases() == []
    finally:
        for p in (child, reused):
            if p.poll() is None:
                p.kill()
                p.wait(timeout=3)


def test_reap_dead_gateway_orphans_skips_live_gateway_and_reaps_dead(tmp_path: Path) -> None:
    store = StateLeaseStore(tmp_path)
    live_gw_child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        start_new_session=True,
    )
    dead_gw_child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        start_new_session=True,
    )
    try:
        store.write_lease(
            model_id="owned-by-live-gw",
            pid=live_gw_child.pid,
            pgid=live_gw_child.pid,
            start_ticks=read_proc_start_ticks(live_gw_child.pid),
            gateway_pid=os.getpid(),  # alive
        )
        store.write_lease(
            model_id="owned-by-dead-gw",
            pid=dead_gw_child.pid,
            pgid=dead_gw_child.pid,
            start_ticks=read_proc_start_ticks(dead_gw_child.pid),
            gateway_pid=99999998,  # dead
        )

        actions = store.reap_dead_gateway_orphans(kill_grace_s=1.0)
        assert len(actions) == 1
        assert actions[0]["model_id"] == "owned-by-dead-gw"
        assert actions[0]["action"] == "reaped_orphan"

        dead_gw_child.wait(timeout=3)
        assert not pid_alive(dead_gw_child.pid)
        assert pid_alive(live_gw_child.pid)
        remaining = store.list_leases()
        assert len(remaining) == 1
        assert remaining[0]["model_id"] == "owned-by-live-gw"
    finally:
        for p in (live_gw_child, dead_gw_child):
            if p.poll() is None:
                p.kill()
                p.wait(timeout=3)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="PR_SET_PDEATHSIG is Linux-only")
def test_pdeathsig_kills_detached_child_on_parent_death(tmp_path: Path) -> None:
    pid_file = tmp_path / "grandchild.pid"
    parent_script = f"""
import os, subprocess, sys, time
from thoth_gateway.dataplane.registry import _make_pdeathsig_preexec
p = subprocess.Popen(
    [sys.executable, "-c", "import time; time.sleep(60)"],
    start_new_session=True,
    preexec_fn=_make_pdeathsig_preexec(os.getpid()),
)
with open({str(pid_file)!r}, "w") as f:
    f.write(str(p.pid))
time.sleep(60)
"""
    parent = subprocess.Popen([sys.executable, "-c", parent_script])
    try:
        deadline = time.monotonic() + 5.0
        while not pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert pid_file.exists()
        grandchild_pid = int(pid_file.read_text().strip())
        assert pid_alive(grandchild_pid)

        # Simulate abrupt gateway crash with SIGKILL.
        parent.kill()
        parent.wait(timeout=3)

        assert _wait_dead(grandchild_pid, timeout_s=3.0)
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait(timeout=3)


def test_server_startup_reconciles_and_shutdown_calls_close(tmp_path: Path) -> None:
    registry = MagicMock()
    registry.reconcile_orphans = MagicMock(return_value=[])
    registry.list_leases = MagicMock(return_value=[{"pid": 123, "model_id": "m1"}])
    registry.close = AsyncMock(return_value=None)

    app = create_gateway_app(registry=registry)
    with TestClient(app) as client:
        resp = client.get("/api/admin/leases")
        assert resp.status_code == 200
        assert resp.json()["leases"] == [{"pid": 123, "model_id": "m1"}]

    registry.reconcile_orphans.assert_called()
    registry.close.assert_awaited_once()
