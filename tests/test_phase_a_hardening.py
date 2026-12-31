"""Phase A hardening & prevent-at-boundary regression tests."""
from __future__ import annotations

import asyncio
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest
import yaml
from fastapi.testclient import TestClient

from thoth_gateway.auth import KeyStore
from thoth_gateway.config import VALID_ENGINE_IDS
from thoth_gateway.dataplane.dataplane import StudioDataPlane
from thoth_gateway.dataplane.registry import (
    Generation,
    HardwareUnavailableError,
    ProcessRegistry,
    RegistryError,
    redact_runtime_env,
)
from thoth_gateway.dataplane.vram import probe_all_gpus_cached
from thoth_gateway.runtime.capabilities import capabilities_for
from thoth_gateway.runtime.dynamic_resolver import DynamicControlPlaneProvider
from thoth_gateway.runtime.launch_spec import EnvSpec, LaunchSpec
from thoth_gateway.runtime.manifest_loader import (
    ModelEntry,
    ReloadableManifestProvider,
    build_catalog_provider,
    build_launch_factory,
    build_model_resolver,
    load_gateway_config,
)
from thoth_gateway.server import create_gateway_app

MOCK_PROPS_ENGINE = textwrap.dedent(
    """\
    import json
    import sys
    from http.server import BaseHTTPRequestHandler, HTTPServer

    port = int(sys.argv[1])
    model_name = sys.argv[2] if len(sys.argv) > 2 else "mock"

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/health":
                body = b'{"status":"ok"}'
                self.send_response(200)
            elif self.path.startswith("/props"):
                body = json.dumps({
                    "default_generation_settings": {"n_ctx": 8192, "temperature": 0.6},
                    "model_alias": model_name,
                    "total_slots": 2,
                }).encode("utf-8")
                self.send_response(200)
            elif self.path.startswith("/slots"):
                body = json.dumps([{"id": 0, "n_ctx": 4096, "is_processing": False}]).encode("utf-8")
                self.send_response(200)
            else:
                body = b'{"error":"not found"}'
                self.send_response(404)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            return

    HTTPServer(("127.0.0.1", port), Handler).serve_forever()
    """
)


MOCK_BROKEN_ENGINE = textwrap.dedent(
    """\
    import sys
    from http.server import BaseHTTPRequestHandler, HTTPServer

    port = int(sys.argv[1])

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/health":
                body = b'{"status":"ok"}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
            elif self.path.startswith("/props") or self.path.startswith("/slots"):
                body = b"internal error"
                self.send_response(500)
                self.send_header("Content-Type", "text/plain")
            else:
                body = b"{}"
                self.send_response(404)
                self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            return

    HTTPServer(("127.0.0.1", port), Handler).serve_forever()
    """
)


@pytest.mark.asyncio
async def test_props_slots_source_tagging_strict_mode_and_runtime_config(tmp_path: Path) -> None:
    engine_py = tmp_path / "mock_props.py"
    engine_py.write_text(MOCK_PROPS_ENGINE, encoding="utf-8")

    entries = [
        ModelEntry(
            id="model-a",
            cmd=[sys.executable, str(engine_py), "${PORT}", "model-a"],
            env={
                "MY_CUSTOM_FLAG": "enabled",
                "HF_TOKEN": "hf_super_secret",
                "OPENAI_API_KEY": "sk-secret-value",
                "DB_PASSWORD": "pw",
            },
            env_unset=["LD_PRELOAD"],
            aliases=["role:coding_worker", "alias-a"],
            engine_id="ik_llama_cpp",
            hardware_id="rx6800_hip",
            canonical_role_id="coding_worker",
            config_sha256="sha_a_123456",
        ),
        ModelEntry(
            id="model-b",
            cmd=[sys.executable, str(engine_py), "${PORT}", "model-b"],
            aliases=["role:vision_worker"],
            engine_id="llama_cpp",
            hardware_id="nvidia_cuda",
            canonical_role_id="vision_worker",
            config_sha256="sha_b_7890",
        ),
    ]
    registry = ProcessRegistry(build_launch_factory(entries), readiness_timeout=10.0)
    dp = StudioDataPlane(
        registry=registry,
        resolve_model=build_model_resolver(entries),
        catalog=build_catalog_provider(entries),
    )
    app = create_gateway_app(registry=registry, dataplane=dp)

    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            # 1. /v1/models exposes manifest role:* aliases
            r_models = await client.get("/v1/models")
            assert r_models.status_code == 200
            model_ids = {m["id"] for m in r_models.json()["data"]}
            assert {"model-a", "role:coding_worker", "alias-a", "model-b", "role:vision_worker"}.issubset(
                model_ids
            )

            # 2. Non-strict /props when stopped returns synthetic 200
            r_syn = await client.get("/props")
            assert r_syn.status_code == 200
            assert r_syn.json()["source"] == "synthetic"
            assert r_syn.headers.get("x-thoth-props-source") == "synthetic"

            r_v1_syn = await client.get("/v1/props")
            assert r_v1_syn.status_code == 200
            assert r_v1_syn.json()["source"] == "synthetic"

            # 3. Strict /props and /slots when stopped fail closed with 503 (no lazy spawn!)
            r_strict_q = await client.get("/props?strict=1")
            assert r_strict_q.status_code == 503
            assert r_strict_q.json()["source"] == "unavailable"
            assert r_strict_q.json()["code"] == "engine_not_ready"

            r_strict_h = await client.get("/v1/props", headers={"X-Thoth-Strict-Props": "1"})
            assert r_strict_h.status_code == 503

            r_slots_q = await client.get("/slots?strict=1")
            assert r_slots_q.status_code == 503
            assert r_slots_q.json()["code"] == "engine_not_ready"
            assert registry.snapshot() == []

            r_slots_h = await client.get("/slots", headers={"X-Thoth-Strict-Props": "1"})
            assert r_slots_h.status_code == 503
            assert registry.snapshot() == []

            # Standard non-strict GET /slots when stopped also fails closed with 503 (never 400 missing_model)
            r_slots_plain_stopped = await client.get("/slots")
            assert r_slots_plain_stopped.status_code == 503
            assert r_slots_plain_stopped.json()["code"] == "engine_not_ready"
            assert registry.snapshot() == []

            # 4. Non-spawning runtime-config when stopped
            r_rc_stopped = await client.get("/api/models/role:coding_worker/runtime-config")
            assert r_rc_stopped.status_code == 200
            rc_stopped = r_rc_stopped.json()
            assert rc_stopped["ok"] is True
            assert rc_stopped["model_id"] == "model-a"
            assert rc_stopped["state"] == "stopped"
            assert rc_stopped["ready"] is False
            assert rc_stopped["argv"] is None
            assert rc_stopped["env"] == {}
            assert rc_stopped["config_sha256"] == "sha_a_123456"
            assert rc_stopped["engine_id"] == "ik_llama_cpp"
            assert rc_stopped["hardware_id"] == "rx6800_hip"
            assert rc_stopped["canonical_role_id"] == "coding_worker"
            assert rc_stopped["props"] is None
            assert rc_stopped["slots"] is None
            assert rc_stopped["props_error"] == "engine_not_ready:stopped"
            assert rc_stopped["slots_error"] == "engine_not_ready:stopped"
            assert registry.snapshot() == []

            # Unknown model -> 404
            r_rc_404 = await client.get("/api/models/does-not-exist/runtime-config")
            assert r_rc_404.status_code == 404

            # 5. Load model-a -> live /props, /slots, and runtime-config
            r_load_a = await client.post("/api/models/model-a/load", json={"keep_alive": -1})
            assert r_load_a.status_code == 200
            assert r_load_a.json()["ttl_seconds"] == 0

            r_live = await client.get("/props")
            assert r_live.status_code == 200
            assert r_live.json()["source"] == "live"
            assert r_live.json()["model_alias"] == "model-a"
            assert r_live.headers.get("x-thoth-props-source") == "live"

            r_live_strict = await client.get("/v1/props?strict=1")
            assert r_live_strict.status_code == 200
            assert r_live_strict.json()["source"] == "live"

            r_slots_live = await client.get("/slots?strict=1")
            assert r_slots_live.status_code == 200
            assert r_slots_live.headers.get("x-thoth-props-source") == "live"
            assert isinstance(r_slots_live.json(), list)
            assert r_slots_live.json()[0]["n_ctx"] == 4096

            # Standard non-strict GET /slots proxies live JSON directly
            r_slots_plain_live = await client.get("/slots")
            assert r_slots_plain_live.status_code == 200
            assert r_slots_plain_live.headers.get("x-thoth-props-source") == "live"
            assert isinstance(r_slots_plain_live.json(), list)
            assert r_slots_plain_live.json()[0]["n_ctx"] == 4096

            r_rc_live = await client.get("/api/models/model-a/runtime-config")
            assert r_rc_live.status_code == 200
            rc_live = r_rc_live.json()
            assert rc_live["state"] == "ready"
            assert rc_live["ready"] is True
            assert rc_live["revision"] == "sha_a_123456"
            assert rc_live["config_sha256"] == "sha_a_123456"
            assert rc_live["engine_id"] == "ik_llama_cpp"
            assert rc_live["hardware_id"] == "rx6800_hip"
            assert rc_live["canonical_role_id"] == "coding_worker"
            assert rc_live["ttl_seconds"] == 0
            assert isinstance(rc_live["argv"], list) and rc_live["argv"][0] == sys.executable
            assert rc_live["env"]["MY_CUSTOM_FLAG"] == "enabled"
            assert rc_live["env"]["HF_TOKEN"] == "***"
            assert rc_live["env"]["OPENAI_API_KEY"] == "***"
            assert rc_live["env"]["DB_PASSWORD"] == "***"
            assert rc_live["env_unset"] == ["LD_PRELOAD"]
            assert rc_live["props"]["source"] == "live"
            assert rc_live["props_error"] is None
            assert rc_live["slots"][0]["id"] == 0
            assert rc_live["slots_error"] is None

            # 6. Load model-b too -> strict /props and /slots without selector return 409
            r_load_b = await client.post("/api/models/model-b/load")
            assert r_load_b.status_code == 200

            r_amb_props = await client.get("/props?strict=1")
            assert r_amb_props.status_code == 409
            assert r_amb_props.json()["code"] == "ambiguous_model"
            assert sorted(r_amb_props.json()["running"]) == ["model-a", "model-b"]

            r_amb_slots = await client.get("/slots", headers={"X-Thoth-Strict-Props": "1"})
            assert r_amb_slots.status_code == 409
            assert r_amb_slots.json()["code"] == "ambiguous_model"

            # Selecting ?model=model-b disambiguates cleanly
            r_sel_props = await client.get("/props?strict=1&model=model-b")
            assert r_sel_props.status_code == 200
            assert r_sel_props.json()["source"] == "live"
            assert r_sel_props.json()["model_alias"] == "model-b"

            r_sel_slots = await client.get("/slots?strict=1&model=model-b")
            assert r_sel_slots.status_code == 200
            assert isinstance(r_sel_slots.json(), list)
    finally:
        await registry.close()


@pytest.mark.asyncio
async def test_strict_props_and_slots_return_503_on_upstream_error(tmp_path: Path) -> None:
    broken_py = tmp_path / "broken_engine.py"
    broken_py.write_text(MOCK_BROKEN_ENGINE, encoding="utf-8")

    entries = [ModelEntry(id="broken", cmd=[sys.executable, str(broken_py), "${PORT}"])]
    registry = ProcessRegistry(build_launch_factory(entries), readiness_timeout=10.0)
    dp = StudioDataPlane(
        registry=registry,
        resolve_model=build_model_resolver(entries),
        catalog=build_catalog_provider(entries),
    )
    app = create_gateway_app(registry=registry, dataplane=dp)
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            assert (await client.post("/api/models/broken/load")).status_code == 200

            r_p = await client.get("/props?strict=1")
            assert r_p.status_code == 503
            assert r_p.json()["code"] == "upstream_props_error"

            r_s = await client.get("/slots?strict=1")
            assert r_s.status_code == 503
            assert r_s.json()["code"] == "upstream_slots_error"

            # Non-strict still falls back to synthetic /props
            r_syn = await client.get("/props")
            assert r_syn.status_code == 200
            assert r_syn.json()["source"] == "synthetic"
    finally:
        await registry.close()


def test_manifest_env_unset_and_revision_and_aliases(tmp_path: Path) -> None:
    manifest = tmp_path / "thoth.yaml"
    manifest.write_text(
        yaml.safe_dump(
            {
                "models": [
                    {
                        "id": "m1",
                        "cmd": ["/bin/true", "--port", "${PORT}"],
                        "env": {"set": {"FOO": "bar"}, "unset": ["BAD_VAR", "OTHER_VAR"]},
                        "aliases": ["role:coding_worker", "role:coding_worker@rx6800_hip"],
                        "config_sha256": "deadbeef1234",
                        "engine_id": "ik_llama_cpp",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    _, entries = load_gateway_config(manifest)
    assert entries[0].env == {"FOO": "bar"}
    assert entries[0].env_unset == ["BAD_VAR", "OTHER_VAR"]

    spec, rev, _ = asyncio.run(build_launch_factory(entries)("m1"))
    assert rev == "deadbeef1234"
    assert spec.env.set == {"FOO": "bar"}
    assert spec.env.unset == ["BAD_VAR", "OTHER_VAR"]

    cat = build_catalog_provider(entries)()
    assert cat[0]["aliases"] == ["role:coding_worker", "role:coding_worker@rx6800_hip"]
    assert cat[0]["routing_aliases"] == ["role:coding_worker", "role:coding_worker@rx6800_hip"]

    # Invalid non-list env.unset fails closed
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        yaml.safe_dump(
            {
                "models": [
                    {
                        "id": "m1",
                        "cmd": ["/bin/true"],
                        "env": {"set": {}, "unset": "NOT_A_LIST"},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="env.unset must be a list"):
        load_gateway_config(bad)


def test_server_calls_registry_release_not_manual_inflight(tmp_path: Path) -> None:
    manifest = tmp_path / "thoth.yaml"
    manifest.write_text(
        yaml.safe_dump(
            {
                "models": [
                    {
                        "id": "m1",
                        "cmd": ["/bin/true", "--port", "${PORT}"],
                        "aliases": ["role:coding_worker"],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    _, entries = load_gateway_config(manifest)
    mp = ReloadableManifestProvider(manifest, initial_entries=entries)

    class _TrackingRegistry:
        def __init__(self) -> None:
            self.release_calls = 0
            self.gen = SimpleNamespace(inflight=0)

        async def acquire(self, model_id: str):
            self.gen.inflight += 1
            return self.gen

        async def ensure_spec(self, model_id: str, **kwargs):
            self.gen.inflight += 1
            return self.gen, True

        def release(self, gen) -> None:
            self.release_calls += 1
            gen.inflight = max(0, gen.inflight - 1)

    # 1. Manifest ensure_role_loaded
    reg_m = _TrackingRegistry()
    client_m = TestClient(create_gateway_app(registry=reg_m, manifest_provider=mp))  # type: ignore[arg-type]
    assert client_m.post("/api/roles/coding_worker/ensure-loaded").status_code == 200
    assert reg_m.release_calls == 1
    assert reg_m.gen.inflight == 0

    # 2. Dynamic ensure_role_loaded
    def fake_get(url: str):
        return 200, {
            "ok": True,
            "model_id": "m1",
            "studio_model_id": "m1",
            "canonical_role_id": "coding_worker",
            "hardware_id": "rx6800_hip",
            "config_sha256": "abc",
        }

    reg_d = _TrackingRegistry()
    dyn = DynamicControlPlaneProvider(http_get=fake_get)
    client_d = TestClient(create_gateway_app(registry=reg_d, dynamic_provider=dyn))  # type: ignore[arg-type]
    assert client_d.post("/api/roles/coding_worker/ensure-loaded").status_code == 200
    assert reg_d.release_calls == 1
    assert reg_d.gen.inflight == 0

    # 3. admin_ensure_spec
    from thoth_gateway.dataplane.spec_validation import compute_spec_config_sha256

    es_spec = {"model_id": "m1", "hardware_id": "rx6800_hip", "executable": "/bin/true", "argv": []}
    es_sha = compute_spec_config_sha256(
        model_id="m1",
        hardware_id="rx6800_hip",
        launch_spec=es_spec,
    )
    assert (
        client_m.post(
            "/api/admin/ensure-spec",
            json={
                "model_id": "m1",
                "hardware_id": "rx6800_hip",
                "config_sha256": es_sha,
                "launch_spec": es_spec,
            },
        ).status_code
        == 200
    )
    assert reg_m.release_calls == 2
    assert reg_m.gen.inflight == 0


@pytest.mark.asyncio
async def test_ttl_seconds_zero_prevents_idle_eviction() -> None:
    async def _noop(model_id: str):
        raise AssertionError("unused")

    registry = ProcessRegistry(_noop, idle_ttl=0.1)
    p_pin = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], text=True)
    p_evict = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], text=True)
    try:
        g_pin = Generation("pinned-by-ttl", "r1", 65101, p_pin, ttl_seconds=0)
        g_evict = Generation("normal", "r1", 65102, p_evict, ttl_seconds=None)
        g_pin.ready = True
        g_evict.ready = True
        g_pin.last_used = 0.0
        g_evict.last_used = 0.0
        registry._active = {"pinned-by-ttl": g_pin, "normal": g_evict}
        registry._generations = {p_pin.pid: g_pin, p_evict.pid: g_evict}

        reaper = asyncio.create_task(registry._reap_idle())
        await asyncio.sleep(0.25)
        registry._closed = True
        reaper.cancel()
        try:
            await reaper
        except asyncio.CancelledError:
            pass

        assert "pinned-by-ttl" in registry._active
        assert "normal" not in registry._active
    finally:
        for gen in (g_pin, g_evict):
            if gen.process.poll() is None:
                gen.process.terminate()
                gen.process.wait(timeout=3)


def test_middleware_auth_covers_all_sensitive_routes(tmp_path: Path) -> None:
    keys = KeyStore(tmp_path / "keys.json")

    async def _noop(model_id: str):
        raise AssertionError("unused")

    reg = ProcessRegistry(_noop)
    dp = StudioDataPlane(registry=reg, resolve_model=lambda m: None, catalog=lambda: [])
    client = TestClient(create_gateway_app(registry=reg, dataplane=dp, key_store=keys))

    protected = [
        ("GET", "/api/keys"),
        ("POST", "/api/keys/abc/rotate"),
        ("DELETE", "/api/keys/abc"),
        ("POST", "/unload"),
        ("GET", "/api/models"),
        ("GET", "/props"),
        ("GET", "/slots?strict=1"),
        ("GET", "/api/runtime/hud"),
        ("GET", "/api/models/m1/runtime-config"),
        ("POST", "/api/keys"),  # keep last so earlier open-access checks run with 0 keys
    ]

    # No keys.json -> open local access preserved (none return 401).
    for method, path in protected:
        resp = client.request(method, path)
        assert resp.status_code != 401, f"{method} {path} unexpectedly returned 401 without keys"

    # Create a key -> all protected routes require Bearer auth; /health and /metrics remain open.
    token = keys.create_key("test")["token"]
    assert client.get("/health").status_code == 200
    assert client.get("/metrics").status_code == 200
    for method, path in protected:
        resp = client.request(method, path)
        assert resp.status_code == 401, f"{method} {path} expected 401, got {resp.status_code}"

    headers = {"Authorization": f"Bearer {token}"}
    assert client.get("/api/keys", headers=headers).status_code == 200
    assert client.get("/api/models", headers=headers).status_code == 200
    assert client.get("/props", headers=headers).status_code == 200
    assert client.get("/api/runtime/hud", headers=headers).status_code == 200


@pytest.mark.asyncio
async def test_hardware_presence_guard_fails_closed_before_spawn() -> None:
    spawn_called = False

    def _boom_popen(*args, **kwargs):
        nonlocal spawn_called
        spawn_called = True
        raise AssertionError("subprocess.Popen must NOT be called when GPU is unavailable!")

    def amd_only_probe():
        return {
            "vendor": "amd",
            "tooling": "drm",
            "gpus": [{"index": 0, "vendor_index": 0, "vendor": "amd", "name": "RX 6800"}],
        }

    def empty_probe():
        return {"vendor": None, "tooling": "none", "gpus": []}

    async def _noop(model_id: str):
        raise AssertionError("unused")

    reg = ProcessRegistry(_noop, hardware_probe=amd_only_probe)

    # 1. NVIDIA Vulkan requested while only AMD present -> 503 HARDWARE_UNAVAILABLE
    nv_vk = LaunchSpec(
        model_id="gtx-model",
        engine_id="llama_cpp",
        engine_install_id="test",
        executable="/usr/bin/llama-server",
        argv=["--device", "Vulkan0"],
        cwd=None,
        env=EnvSpec(
            set={"VK_ICD_FILENAMES": "/usr/share/vulkan/icd.d/nvidia_icd.json"},
            unset=[],
        ),
    )
    with patch("thoth_gateway.dataplane.registry.subprocess.Popen", side_effect=_boom_popen):
        with pytest.raises(HardwareUnavailableError) as exc_nv:
            await reg._start(nv_vk, "r1", None)
    assert exc_nv.value.code == "HARDWARE_UNAVAILABLE"
    assert exc_nv.value.http_status == 503
    status, payload, code = RegistryError.response(exc_nv.value)
    assert status == 503
    assert payload["code"] == "HARDWARE_UNAVAILABLE"
    assert code == "hardware_unavailable"
    assert not spawn_called

    # 2. Vulkan1 requested with only 1 GPU -> 503 HARDWARE_UNAVAILABLE
    vk1 = LaunchSpec(
        model_id="vk1-model",
        engine_id="llama_cpp",
        engine_install_id="test",
        executable="/usr/bin/llama-server",
        argv=["--device", "Vulkan1"],
        cwd=None,
        env=EnvSpec(),
    )
    with pytest.raises(HardwareUnavailableError):
        await reg._admit_launch(vk1)

    # 3. ROCm0 requested when no GPUs present -> 503 HARDWARE_UNAVAILABLE
    reg_empty = ProcessRegistry(_noop, hardware_probe=empty_probe)
    rocm0 = LaunchSpec(
        model_id="rocm-model",
        engine_id="unsloth_llama_rocm",
        engine_install_id="test",
        executable="/usr/bin/llama-server",
        argv=["--device", "ROCm0", "--fit", "on", "--fit-target", "2560"],
        cwd=None,
        env=EnvSpec(set={"HIP_VISIBLE_DEVICES": "0"}),
    )
    with pytest.raises(HardwareUnavailableError):
        await reg_empty._admit_launch(rocm0)

    # 4. Optional device_lister rejects missing Vulkan0 even if GPU probe sees AMD
    reg_listed = ProcessRegistry(
        _noop,
        hardware_probe=amd_only_probe,
        device_lister=lambda spec: ["ROCm0"],
    )
    amd_vk0 = LaunchSpec(
        model_id="vk0-amd",
        engine_id="llama_cpp",
        engine_install_id="test",
        executable="/usr/bin/llama-server",
        argv=["--device", "Vulkan0"],
        cwd=None,
        env=EnvSpec(set={"VK_ICD_FILENAMES": "/usr/share/vulkan/icd.d/radeon_icd.x86_64.json"}),
    )
    with pytest.raises(HardwareUnavailableError):
        await reg_listed._admit_launch(amd_vk0)

    # 5. CPU spec and selector-less spec bypass probe cleanly
    cpu_spec = LaunchSpec(
        model_id="cpu-m",
        engine_id="llama_cpp",
        engine_install_id="test",
        executable="/bin/true",
        argv=["--device", "CPU"],
        cwd=None,
        env=EnvSpec(),
    )
    assert await reg_empty._admit_launch(cpu_spec) is None

    plain_spec = LaunchSpec(
        model_id="plain-m",
        engine_id="custom",
        engine_install_id="test",
        executable="/bin/true",
        argv=[],
        cwd=None,
        env=EnvSpec(),
    )
    assert await reg_empty._admit_launch(plain_spec) is None

    # 6. Present device passes check
    assert await reg._admit_launch(amd_vk0) is None


def test_probe_all_gpus_cached_and_redaction_and_ik_llama_cpp() -> None:
    calls = 0

    def _fake_probe(_drm_root=None):
        nonlocal calls
        calls += 1
        return {"vendor": "amd", "gpus": [{"index": 0, "vendor": "amd"}], "tooling": "drm", "error": None}

    with patch("thoth_gateway.dataplane.vram.probe_all_gpus", side_effect=_fake_probe):
        r1 = probe_all_gpus_cached(ttl_seconds=5.0, force=True)
        r2 = probe_all_gpus_cached(ttl_seconds=5.0)
        assert calls == 1
        assert r1 == r2

    redacted = redact_runtime_env(
        {
            "API_KEY": "secret",
            "HF_TOKEN": "hf_123",
            "MY_AUTH_HEADER": "Bearer xyz",
            "CUDA_VISIBLE_DEVICES": "0",
            "VK_ICD_FILENAMES": "/usr/share/vulkan/icd.d/radeon_icd.x86_64.json",
        }
    )
    assert redacted["API_KEY"] == "***"
    assert redacted["HF_TOKEN"] == "***"
    assert redacted["MY_AUTH_HEADER"] == "***"
    assert redacted["CUDA_VISIBLE_DEVICES"] == "0"
    assert redacted["VK_ICD_FILENAMES"].endswith("radeon_icd.x86_64.json")

    assert "ik_llama" in VALID_ENGINE_IDS
    assert "ik_llama_cpp" in VALID_ENGINE_IDS
    assert capabilities_for("ik_llama_cpp").family == capabilities_for("ik_llama").family
