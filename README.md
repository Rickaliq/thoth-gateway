# thoth-gateway

**Single-port local AI model-serving gateway** with manifest-based engine supervision, GPU/VRAM admission, API key lifecycle management, and a streaming ASGI dataplane for OpenAI-compatible inference.

Named after **Thoth**, the ancient Egyptian deity of knowledge, writing, and measurement, `thoth-gateway` consolidates fragmented local inference endpoints (model proxy, process supervisor, and auth) into one clean, MIT-licensed Python package listening on port `18380`.

![thoth-gateway lazy-spawn and idle-TTL demo](assets/demo.gif)

---

## Key Features

- **Unified Single-Port Gateway (`:18380`)**: Serves `/health`, `/metrics`, `/api/keys*`, `/api/proxy`, and `/v1/*` OpenAI-compatible inference routes from a single FastAPI + ASGI process.
- **Lazy-Spawn & Idle-TTL Eviction**: Automatically spawns local engines on first request from `thoth.yaml` and unloads idle models after `idle_ttl_seconds` (or `--idle-ttl`) for unattended 24/7 homelab operation.
- **Prometheus Metrics (`/metrics`)**: Zero-dependency Prometheus exposition endpoint (`thoth_requests_total`, `thoth_requests_inflight`, `thoth_models_loaded`, `thoth_model_loaded`, `thoth_idle_ttl_seconds`).
- **Native Streaming ASGI Dataplane**: Zero-copy SSE streaming, request routing, token usage accounting, latency/TTFT observation, and concurrency control via `StudioDataPlane`.
- **Manifest-Based Process Supervision**: Lifecycle management (`ProcessRegistry`, `LaunchSpec`, `EngineLauncher`, `manifests`) for `llama.cpp` and compatible local inference runtimes.
- **VRAM & GPU Admission**: Pre-flight memory estimation and GPU reservation tracking (`vram.py`, `vram_estimates.py`).
- **API Key Management**: Built-in `KeyStore` with key creation, rotation, and revocation endpoints (`/api/keys`).
- **Optional Legacy Port Bridge**: Supports `--legacy-proxy-port 2000` (off by default) for gradual migration of older clients.

---

## Architecture

```text
Clients (OpenAI SDK, Goose, Hermes, OpenCode, Pi, etc.)
                        │
                        ▼
        http://127.0.0.1:18380  (thoth-gateway)
        ├── GET  /health           Gateway liveness & version
        ├── GET  /metrics          Prometheus metrics exposition
        ├── GET  /api/proxy        Running model & dataplane status
        ├── *    /api/keys*        API key create / rotate / delete
        └── *    /v1/*             StudioDataPlane (streaming ASGI)
                                        │
                                        ▼
                               ProcessRegistry
                          (llama-server / engines)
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

Start the gateway standalone with a `thoth.yaml` manifest (see [`thoth.example.yaml`](thoth.example.yaml)):

```bash
thoth-gateway serve --config thoth.example.yaml --port 18380 --idle-ttl 300
```

Or run without a manifest (for custom `create_gateway_app` / companion integrations):

```bash
thoth-gateway serve --port 18380
```

Optionally expose the legacy proxy port (`2000`) during migration:

```bash
thoth-gateway serve --port 18380 --legacy-proxy-port 2000
```

Verify health and proxy status:

```bash
curl http://127.0.0.1:18380/health
# {"status":"ok","gateway":"thoth-gateway","version":"0.1.0"}

curl http://127.0.0.1:18380/api/proxy
# {"online":true,"gateway":"thoth-gateway","running":[]}
```

Embed into an existing FastAPI application:

```python
from thoth_gateway.server import create_gateway_app

app = create_gateway_app()
```

---

## Running Tests

```bash
pytest -v
```

---

## Attribution & License

`thoth-gateway` is released under the **MIT License** (see [LICENSE](LICENSE)) and is built by harvesting and consolidating the runtime launcher, engine definitions, and streaming ASGI dataplane from:

- **[llama.cpp Studio](https://github.com/lapy/llama-cpp-studio)** — MIT License, Copyright (c) 2024 llama.cpp Studio
- **[llama-swap](https://github.com/mostlygeek/llama-swap)** — MIT License, Copyright (c) 2024 Benson Wong (via llama.cpp Studio's native proxy)

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for full upstream license texts.
