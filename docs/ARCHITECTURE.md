# 0-thoth Architecture

## Layer Placement & Canonical Mapping
`0-thoth` (`thoth-gateway`) is **Layer 2 (Applications & Products — Single-Port `:18380` Inference Gateway & Process Supervisor)**, matching `0-Brain/docs/architecture/c4/generated-ecosystem.c4` (`ecosystem.layer_2.p_0_thoth`) and `0-thoth/contracts.yaml` (`layer: 2`).

- **Owned surface:** Single-port (`:18380`) OpenAI/Anthropic/Audio/Realtime-compatible gateway, manifest-based engine supervision (`ProcessRegistry`, `LaunchSpec`), VRAM admission (`VramAdmission`), process state leases (`StateLeaseStore`), and API key lifecycle (`KeyStore`).
- **Sibling/consumer boundary:** `0-inference` (Layer 2) supplies hardware policy and compiled `LaunchSpec` inputs; `0-harness` (Layer 3) invokes `:18380` for Tier 1 (`LFM3-Omni-2B` `/v1/realtime` on `GTX 1070`) and Tier 3 (`RX 6800`) model serving.

## Boundary Gates
1. `thoth-gateway-single-port-gate`: Enforces single-port `:18380` HTTP/WebSocket routing and request/response normalization via `create_gateway_app` and `StudioDataPlane`.
2. `process-registry-launch-gate`: Enforces manifest-based lazy engine spawning, `always_resident` lifecycle, and `LaunchSpec` validation via `ProcessRegistry` and `LaunchSpec`.
3. `vram-admission-and-lease-gate`: Enforces pre-spawn GPU/VRAM admission and crash-safe PID/start-ticks process leases via `VramAdmission`, `VramAdmissionError`, and `StateLeaseStore`.
4. `api-key-auth-gate`: Enforces API key authentication and lifecycle via `KeyStore`.

## Evidence & Verification
- Test suite: `PYTHONPATH=src .venv/bin/python -m pytest -q` (covers manifest lazy spawn, idle TTL eviction, `always_resident`, `/v1/realtime` WebSocket proxy, VRAM admission, and `StateLeaseStore`).
- Receipt log: `docs/evidence/boundary-gate-receipts.md`.

## Contract Summary (Auto-Synced)
<!-- 0-MEGA:AUTO:START -->
- **Layer:** `2`
- **Owned Scope (`owns`):**
  - Single-port (:18380) OpenAI/Anthropic/Audio-compatible inference gateway (thoth-gateway)
  - Manifest-based engine supervision (ProcessRegistry, EngineLauncher, LaunchSpec)
  - VRAM admission and API key lifecycle management (KeyStore)
- **Dependencies (`depends_on`):**
  - _(none)_
- **Forbidden Dependencies (`forbidden_depends_on`):**
  - _(none)_
- **Boundary Gates (`boundary_gates`):**
  - `thoth-gateway-single-port-gate` (`src/thoth_gateway/server.py`)
  - `dataplane-dispatch-gate` (`src/thoth_gateway/dataplane/dataplane.py`)
  - `process-registry-launch-gate` (`src/thoth_gateway/dataplane/registry.py`, `src/thoth_gateway/runtime/launch_spec.py`)
  - `vram-admission-gate` (`src/thoth_gateway/dataplane/vram.py`)
  - `state-lease-gate` (`src/thoth_gateway/dataplane/state_lease.py`)
  - `api-key-auth-gate` (`src/thoth_gateway/auth.py`)
<!-- 0-MEGA:AUTO:END -->
