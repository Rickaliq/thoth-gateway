# Changelog

All notable changes to `thoth-gateway` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.6.2] - 2026-12-13

### Fixed
- **Python 3.10 Compatibility**: Replaced `asyncio.timeout()` (Python 3.11+) in `dataplane.py` and `transport.py` with `asyncio.wait_for()` and handled `asyncio.TimeoutError` explicitly.

## [0.6.1] - 2026-12-13

### Fixed
- **Packaging Dependencies**: Added missing `aiohttp>=3.9.0` runtime dependency to `pyproject.toml` (required by `thoth_gateway.dataplane.transport`).

## [0.6.0] - 2026-12-13

### Added
- **Crash-Safe State Lease Store (`StateLeaseStore`)**: Durable file-backed leases (`runtime/leases/<pid>.json`) recording `model_id`, `pid`, `pgid`, `/proc/<pid>/stat` `start_ticks` (PID-reuse safe), `gateway_pid`, `ttl_seconds`, and `expires_at` across start/lease/release/stop.
- **Linux Parent-Death Signal (`PR_SET_PDEATHSIG`)**: `ProcessRegistry._start()` sets `PR_SET_PDEATHSIG` (`SIGTERM`) via `preexec_fn` with a parent-PID race check so child engine processes are signaled immediately if the gateway dies unexpectedly.
- **Startup & External Orphan Reconciliation**: Automatic startup `reconcile_orphans()` plus `StateLeaseStore.reap_dead_gateway_orphans()` for external watchdogs (e.g., `0-inference` Companion).
- **Lease Admin Endpoints**: `GET /api/admin/leases` and `POST /api/admin/leases/reconcile`.
- **CI & Release Documentation**: Added `CHANGELOG.md`, GitHub Actions pytest CI (`.github/workflows/ci.yml`), and updated `README.md`.

### Fixed
- **Clean Shutdown Teardown**: `server.py` shutdown hook now calls `ProcessRegistry.close()` and `reconcile_orphans()` (previously checked non-existent `shutdown()` / `stop_all()` attributes), terminating all managed engine process groups before exit.

## [0.5.0] - 2026-12-12

### Added
- **Runtime Spec Provisioning & Validation**: Added `POST /api/admin/validate-spec`, `POST /api/admin/ensure-spec` (fail-loud validation), and `DELETE /api/admin/ensure-spec/{model_id}`.
- **Workstation VRAM Envelopes**: Added `workstation_envelope` VRAM margins (`idle`, `work`, `heavy`) in `vram.py` to protect desktop/workstation headroom during concurrent GPU workloads.

### Fixed
- **Spec Override Routing & Sampling Flags**: Honored `ensure-spec` overrides on load and model routing in `StudioDataPlane` / `ProcessRegistry`, and stripped boot-time sampling flags from engine launch commands.

## [0.4.0] - 2026-12-12

### Added
- **TurnHookPipeline & Streaming Interception**: Added optional `TurnHookPipeline` (`--hooks-config` / `THOTH_HOOKS_CONFIG`) for `/v1/chat/completions`, including streaming hook interception (`hooks.py`, `interceptor.py`).
- **Layer Controls & Runtime Lanes**: Added `layers.py` with `GET`/`PUT`/`POST /api/admin/layers` and `GET /api/runtime/lanes`.

### Fixed
- **Pure-ASGI Middleware & Ownership**: Converted middleware to pure-ASGI, fixed `$` substitution handling, and standardized `owned_by` to `0-thoth`.

## [0.3.0] - 2026-12-11

### Added
- **Dynamic Role Resolution**: Added `DynamicModelResolver` (`--resolver-url` / `THOTH_RESOLVER_URL`) for live `0-inference` control-plane integration.
- **Role & Cache Endpoints**: Added `POST /api/roles/{role_id}/ensure-loaded` and `POST /api/admin/invalidate-cache`.
- **Local Model Manifest**: Added `thoth.yaml` manifest for 38 local models with readable IDs.

## [0.2.0] - 2026-12-10

### Added
- **Standalone Manifest Loader**: Added `manifest_loader.py`, `--config` / `THOTH_CONFIG`, `thoth.example.yaml`, and E2E mock-engine tests.
- **Idle-TTL Eviction & Observability**: Wired `--idle-ttl` eviction, zero-dependency Prometheus `/metrics` endpoint, and `assets/demo.gif`.

## [0.1.0] - 2026-12-10

### Added
- **Initial Release**: Single-port (`:18380`) local AI model-serving gateway consolidating `StudioDataPlane`, `ProcessRegistry`, `EngineLauncher`, `KeyStore`, `vram.py`, `/health`, `/api/proxy`, `/api/keys*`, `/v1/*`, and optional `--legacy-proxy-port`.
