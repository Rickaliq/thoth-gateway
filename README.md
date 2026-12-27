# thoth-gateway

[![CI](https://github.com/Rickaliq/thoth-gateway/actions/workflows/ci.yml/badge.svg)](https://github.com/Rickaliq/thoth-gateway/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/Rickaliq/thoth-gateway)](https://github.com/Rickaliq/thoth-gateway/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Single-port local AI model-serving gateway** with manifest-based engine supervision, GPU/VRAM admission, crash-safe process leases, dynamic role resolution, turn hooks, and a streaming ASGI dataplane for OpenAI-compatible inference.

Named after **Thoth**, the ancient Egyptian deity of knowledge, writing, and measurement, `thoth-gateway` consolidates fragmented local inference endpoints (model proxy, process supervisor, VRAM admission, and auth) into one clean, MIT-licensed Python package listening on port `18380`.

![thoth-gateway lazy-spawn and idle-TTL demo](assets/demo.gif)

---

## Key Features

- **Unified Single-Port Gateway (`:18380`)**: Serves `/health`, `/metrics`, `/api/keys*`, `/api/proxy`, `/api/runtime/lanes`, `/api/roles/*`, `/api/admin/*`, and `/v1/*` OpenAI-compatible inference routes from a single FastAPI + ASGI process.
- **Lazy-Spawn & Idle-TTL Eviction**: Automatically spawns local engines on first request from `thoth.yaml` (or dynamic resolver) and unloads idle models after `idle_ttl_seconds` (or `--idle-ttl`) for unattended 24/7 homelab operation.
- **Crash-Safe State Leases & Orphan Reconciliation**:
  - Durable file-backed leases (`runtime/leases/<pid>.json`) via `StateLeaseStore` tracking `model_id`, `pid`, `pgid`, `/proc/<pid>/stat` `start_ticks` (PID-reuse safe), `gateway_pid`, and `expires_at`.
  - Linux `PR_SET_PDEATHSIG` (`SIGTERM`) in `ProcessRegistry._start()` so child engines are signaled immediately if the gateway dies unexpectedly.
  - Clean shutdown teardown (`ProcessRegistry.close()` + `reconcile_orphans()`), automatic startup orphan cleanup, and `reap_dead_gateway_orphans()` for external watchdogs.
- **Dynamic Role Resolution & Runtime Spec Provisioning**:
  - Integrates with an external control plane via `--resolver-url` (`DynamicModelResolver`) with `/api/roles/{role_id}/ensure-loaded` and `/api/admin/invalidate-cache`.
  - Runtime spec validation and provisioning via `/api/admin/validate-spec` and `/api/admin/ensure-spec` (fail-loud validation, spec-override routing, boot-time sampling flag stripping).
- **Workstation VRAM Envelopes & Admission**: Pre-flight memory estimation and GPU reservation tracking (`vram.py`, `vram_estimates.py`) with `workstation_envelope` margins (`idle`, `work`, `heavy`).
- **Turn Hooks & Layer Controls**:
  - Optional `TurnHookPipeline` (`--hooks-config`) supporting pre/post-turn and streaming hook interception on `/v1/chat/completions`.
  - Runtime layer controls (`layers.py`) exposed via `/api/admin/layers`.
- **Prometheus Metrics (`/metrics`)**: Zero-dependency Prometheus exposition endpoint (`thoth_gateway_info`, `thoth_requests_total`, `thoth_requests_inflight`, `thoth_models_loaded`, `thoth_model_loaded`, `thoth_idle_ttl_seconds`).
- **Native Streaming ASGI Dataplane**: Zero-copy SSE streaming, request routing, token usage accounting, latency/TTFT observation, and concurrency control via `StudioDataPlane`.
- **API Key Management & Bearer Auth**: Built-in `KeyStore` with key creation, rotation, and revocation endpoints (`/api/keys` and `thoth-gateway keys`). When no keys exist, local access is open; once a key is created, `/v1/*`, `/api/admin/*`, `/api/models/*`, `/api/roles/*`, `/api/proxy`, and `/api/runtime/lanes` require `Authorization: Bearer sk-thoth-...`.
- **Optional Legacy Port Bridge**: Supports `--legacy-proxy-port 2000` (off by default) for gradual migration of older clients.

---

## Architecture

```text
Clients (OpenAI SDK, Goose, Hermes, OpenCode, Pi, agent orchestrators, etc.)
                        │
                        ▼
        http://127.0.0.1:18380  (thoth-gateway)
        ├── GET    /health                        Gateway liveness & version
        ├── GET    /metrics                       Prometheus metrics exposition
        ├── GET    /api/proxy                     Running model & dataplane status
        ├── GET    /api/runtime/lanes             Configured GPU/runtime lanes
        ├── POST   /api/models/{model_id}/load         Pre-warm / load a manifest model
        ├── POST   /api/models/{model_id}/unload       Unload a running model
        ├── POST   /api/roles/{role_id}/ensure-loaded
        ├── *      /api/keys*                     API key create / rotate / delete
        ├── *      /api/admin/ensure-spec*        Dynamic runtime spec provisioning
        ├── POST   /api/admin/validate-spec       Pre-flight LaunchSpec validation
        ├── GET    /api/admin/leases              Inspect active/stale process leases
        ├── POST   /api/admin/leases/reconcile    Reap orphaned engine process groups
        ├── *      /api/admin/layers              Runtime layer controls
        ├── POST   /api/admin/invalidate-cache    Invalidate dynamic resolver cache
        └── *      /v1/*                          StudioDataPlane (streaming ASGI + hooks)
                                                        │
                                                        ▼
                                               ProcessRegistry
                                          (StateLeaseStore + PR_SET_PDEATHSIG)
                                                        │
                                                        ▼
                                            llama-server / local engines
```

---

## Installation

```bash
git clone https://github.com/Rickaliq/thoth-gateway.git
cd thoth-gateway
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

---

## Quickstart

Generate a manifest from your local `.gguf` directory (or start from [`thoth.example.yaml`](thoth.example.yaml)), validate it, and start the gateway:

```bash
thoth-gateway init --models-dir /models --output thoth.yaml
thoth-gateway validate --config thoth.yaml
thoth-gateway doctor --config thoth.yaml
thoth-gateway serve --config thoth.yaml --port 18380 --idle-ttl 300
```

Or connect to an external control plane with a fallback manifest and turn hooks (see [`hooks.example.yaml`](hooks.example.yaml)):

```bash
thoth-gateway serve \
  --port 18380 \
  --resolver-url http://127.0.0.1:18381 \
  --config thoth.yaml \
  --hooks-config hooks.example.yaml
```

A generic systemd unit template is provided at [`contrib/thoth-gateway.service`](contrib/thoth-gateway.service).

Optionally expose the legacy proxy port (`2000`) during migration:

```bash
thoth-gateway serve --port 18380 --legacy-proxy-port 2000
```

Verify health, proxy status, and leases:

```bash
curl http://127.0.0.1:18380/health
# {"status":"ok","gateway":"thoth-gateway","version":"0.7.0"}

curl http://127.0.0.1:18380/api/proxy
# {"online":true,"gateway":"thoth-gateway","running":[]}

curl http://127.0.0.1:18380/api/admin/leases
```

### CLI Options (`thoth-gateway serve`)

| Flag | Env Var | Default | Description |
| :--- | :--- | :--- | :--- |
| `--host` | — | `127.0.0.1` | Bind host |
| `--port` | — | `18380` | Primary gateway port |
| `--config` | `THOTH_CONFIG` | `None` | Path to `thoth.yaml` manifest (also fallback when `--resolver-url` is set) |
| `--resolver-url` | `THOTH_RESOLVER_URL` | `None` (with `--config`), else `http://127.0.0.1:18381` | External control-plane URL |
| `--idle-ttl` | — | `None` | Unload idle models after `N` seconds (overrides `thoth.yaml`) |
| `--legacy-proxy-port` | — | `None` | Optional transition port (e.g. `2000`) serving the same ASGI app |
| `--hooks-config` | `THOTH_HOOKS_CONFIG` | `None` | Optional hooks YAML path (overrides `hooks:` in `thoth.yaml`) |

Embed into an existing FastAPI application:

```python
from thoth_gateway.server import create_gateway_app

app = create_gateway_app()
```

---

## Benchmarking with Osiris Bench

Pair `thoth-gateway` with [**osiris-bench**](https://github.com/Rickaliq/osiris-bench) to run fail-closed, hash-pinned benchmark suites against any model served on port `18380`:

```bash
# Start thoth-gateway on :18380, then evaluate a served model via OpenAI-compatible API
osiris run \
  --model <model-id> \
  --runtime openai_compat \
  --base-url http://127.0.0.1:18380/v1 \
  --role router_triage \
  --mode remote \
  --suite smoke
```

---

## Running Tests

```bash
uv run ruff check
uv run pytest -v
```

---

## Ecosystem & Related Projects

- [**osiris-bench**](https://github.com/Rickaliq/osiris-bench) — Fail-closed, receipt-backed LLM and CLI harness benchmarking suite (Apache-2.0) that targets `thoth-gateway` (`http://127.0.0.1:18380/v1`) or direct `llama-server` / API endpoints.

---

## Changelog & Releases

See [CHANGELOG.md](CHANGELOG.md), [CONTRIBUTING.md](CONTRIBUTING.md), and [GitHub Releases](https://github.com/Rickaliq/thoth-gateway/releases) for versioned release notes.

---

## Attribution & License

`thoth-gateway` is released under the **MIT License** (see [LICENSE](LICENSE)) and is built by harvesting and consolidating the runtime launcher, engine definitions, and streaming ASGI dataplane from:

- **[llama.cpp Studio](https://github.com/lapy/llama-cpp-studio)** — MIT License, Copyright (c) 2024 llama.cpp Studio
- **[llama-swap](https://github.com/mostlygeek/llama-swap)** — MIT License, Copyright (c) 2024 Benson Wong (via llama.cpp Studio's native proxy)

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for full upstream license texts.
