# Single-Source-of-Truth Promoted Models & Role Matching (Option B+)

- **Date:** 2026-12-24
- **WorkUnit:** `wu-0-thoth-single-source-of-truth-20261224-056336`
- **Repos:** `control-plane` (authority), `0-thoth` (`:18380` standalone dataplane), `agent-harness` (role-selector callers)
- **Boundary Contract:** Preserves `inference-boundary-v1` (one-way `control-plane -> 0-thoth`; `0-thoth` keeps `depends_on: []`).

## Summary of Approved Proposals (`all` = `1a..7a`)

1. **Option B+ (One-way atomic snapshot + hot-reload):**
   - `control-plane` remains the sole source of truth for promoted models, role matching, and compiled `LaunchSpec`s.
   - `LaunchSpecCompiler.export_thoth_manifest()` emits a `manifest_loader`-compatible `thoth.yaml` atomically (`cmd`, flat `env`, top-level `idle_ttl_seconds`, `aliases: ["role:<id>", "role:<id>@<hw>"]`, `always_resident`, `canonical_role_id`, `hardware_id`, `config_sha256`, `engine_id`, `vram_estimate_mib`, and a generated header comment).
   - `0-thoth` exposes authenticated `POST /api/admin/reload-manifest` to atomically reload `thoth.yaml` in memory (updating resolver, launch factory, catalog, and `always_resident_models`) with zero runtime dependency on `:18381`.
   - `--resolver-url` / `THOTH_RESOLVER_URL` remains deprecated/off-by-default.

2. **Fail-closed status codes & provenance headers everywhere:**
   - Unresolved `role:*` selectors return HTTP `409` (`no_qualified_model_for_role`) instead of `404` or silent fallback.
   - Missing/unloaded manifest or unreachable control-plane (when `dynamic_provider` is explicitly enabled) returns HTTP `503` (`control_plane_unreachable` / `manifest_unavailable`).
   - `manifest_loader.build_model_resolver()` populates `LAST_RESOLVED_PROVENANCE` so `x-thoth-resolved-model`, `x-thoth-role`, `x-thoth-config-hash`, and `x-thoth-resolution-source` are emitted on every resolved response in both static-manifest and dynamic modes.
   - `DynamicControlPlaneProvider.resolve_model()` removes silent `_fallback_aliases` matching for `role:*` selectors.

3. **Engine, ROCm/HIP, and `always_resident` parity:**
   - Add `unsloth_llama_rocm`, `llama_rocm_rdna_boosts`, `ik_llama_hip`, `llama_cuda_sm61`, and `bonsai` to `VALID_ENGINE_IDS` in `0-thoth/src/thoth_gateway/config.py`.
   - Add `ROCM` / `HIP` → `rx6800_hip` (and check `gtx1070_cuda0` / `rx6800_vulkan1` lane mapping) in `_infer_fallback_hardware_id`.
   - Remove hardcoded `"atomicchat-lfm3-omni-2b-gguf-q8-0"` fallback in `/v1/realtime` (`server.py:490`).
   - Support `always_resident` from `canonical_roles.yaml` / promotion metadata during manifest export and reload.

4. **Migrate `agent-harness` `PANTHEON_ROLE_ROUTES` to `role:<canonical>@<lane>`:**
   - Add `omni_sensory` (aliases `system1`, `omni`) to `control-plane/data/config/canonical_roles.yaml` and map Pantheon aliases (`triage`, `architect`, `coder`, `swarm`, `decision`) cleanly to canonical roles.
   - Replace concrete `model_id` strings in `agent-harness/clients/inference.py` (`PANTHEON_ROLE_ROUTES`) with `role:<canonical_role_id>@<lane>` selectors.
   - Capture `x-thoth-resolved-model`, `x-thoth-role`, `x-thoth-config-hash`, and `x-thoth-resolution-source` response headers in `agent-harness/pantheon/voice_router.py` and surface them in `TraceEvent.metadata`.

5. **Automatic promotion finalization & eliminate reverse `thoth.yaml` read:**
   - Invoke `finalize_verified_promotion()` (passing optional `THOTH_API_KEY` bearer header and calling `POST /api/admin/reload-manifest` + `POST /api/admin/invalidate-cache`) from `control-plane` promotion/selection endpoints (`app.py`), surfacing sync status/warnings loudly rather than silently ignoring failures.
   - Remove the reverse fallback read of `0-thoth/thoth.yaml` in `control-plane/companion/launch_spec_compiler.py:638-664`.

6. **Regression & round-trip verification:**
   - `0-thoth`: `VALID_ENGINE_IDS`, ROCm/`rx6800_hip` mapping, fail-closed `409`/`503` for `role:*` (both manifest & dynamic modes), provenance headers on manifest-mode requests, `POST /api/admin/reload-manifest`, and `/v1/realtime` no-hardcoded-model check.
   - `control-plane`: `export_thoth_manifest()` schema round-trip compatibility with `0-thoth`'s `load_gateway_config()`, `canonical_roles.yaml` Pantheon alias resolution, `finalize_verified_promotion()` auth header & reload URL, and zero reverse `thoth.yaml` reads.
   - `agent-harness`: `test_pantheon_voice_router.py` asserts `role:*` selectors and provenance header propagation into `x_pantheon_trace`.
   - Contract verification: `contract_runner.py check --all` for `0-thoth`, `control-plane`, `agent-harness`.

## Execution Status (2026-12-24)

### Completed in `0-thoth` (`41 passed`, `contract_runner.py check --all` -> `PASS`)
- `src/thoth_gateway/config.py`: Added `unsloth_llama_rocm`, `llama_rocm_rdna_boosts`, `ik_llama_hip`, `llama_cuda_sm61`, and `bonsai` to `VALID_ENGINE_IDS`.
- `src/thoth_gateway/runtime/dynamic_resolver.py`: Added `LAST_RESOLUTION_ERROR`, added `ROCM`/`HIP` -> `rx6800_hip` and explicit `hardware_id` support in `_infer_fallback_hardware_id()`, and removed silent `_fallback_aliases` fallback on `role:*` selectors (`409` missing promoted role / `503` unreachable control plane).
- `src/thoth_gateway/runtime/manifest_loader.py`: Extended `ModelEntry` (`engine_id`, `hardware_id`, `canonical_role_id`, `config_sha256`, `vram_estimate_mib`), accepted flat `env` or `{set, unset}`, populated `LAST_RESOLVED_PROVENANCE` (`resolution_source: "manifest"`) and `LAST_RESOLUTION_ERROR` (`409`), and added thread-safe `ReloadableManifestProvider`.
- `src/thoth_gateway/dataplane/dataplane.py`: Emits explicit `409`/`503` JSON errors when `LAST_RESOLUTION_ERROR` is set (bypassing `_resolve_override_or_active` and avoiding `404 unknown model`).
- `src/thoth_gateway/server.py` & `src/thoth_gateway/cli.py`: Resets `LAST_RESOLUTION_ERROR` per request, wires `ReloadableManifestProvider`, adds `POST /api/admin/reload-manifest`, reloads manifest on `POST /api/admin/invalidate-cache`, supports manifest mode on `POST /api/roles/{role_id}/ensure-loaded` with `409`/`503` codes, syncs `always_resident_models` on reload, and removes hardcoded `"atomicchat-lfm3-omni-2b-gguf-q8-0"` fallback from `/v1/realtime` (closes `1008` when unset and no `role:omni_sensory` / active omni model exists).
- `tests/test_single_source_manifest.py`: Added regression suite covering all new behaviors.

### Pending Cross-Project Edits (Blocked by Workspace PolicyGate — Do Not Bypass)
PolicyGate denied direct writes from the `0-thoth` workspace into `control-plane` and `agent-harness`, requiring delegation via `meta-dispatch`, `workunit-runner`, `dispatch_goose.py`, or running directly in each owning workspace:

1. **`control-plane` (apply in `projects/control-plane` workspace):**
   - `data/config/canonical_roles.yaml`: Add `omni_sensory` (`always_resident: true`, aliases `system1`, `omni`, `realtime`), plus `triage`, `decision`, `swarm` -> `router_triage`, `coder` -> `coding_worker`, `architect` -> `deep_reasoner`.
   - `companion/launch_spec_compiler.py`:
     - Remove reverse fallback read of `0-thoth/thoth.yaml` (`lines 638-664`).
     - Update `export_thoth_manifest()` (`lines 1175-1225`) to emit `manifest_loader`-compatible schema: auto-generated header comment, top-level `idle_ttl_seconds`, `models` list with `id`, `cmd` (`[executable, *argv]` with `${PORT}`/`${HOST}` placeholders), flat `env`, `engine_id`, `hardware_id`, `canonical_role_id`, `vram_estimate_mib`, `config_sha256`, `always_resident`, merged `aliases: ["role:<cid>", "role:<cid>@<hw>"]`, and surface `errors` instead of silently dropping `LaunchSpecCompileError`.
   - `companion/benchmark_feedback.py`: Attach `Authorization: Bearer $THOTH_API_KEY` (when set) in `finalize_verified_promotion()` and surface `manifest_compile_errors`.
   - `companion/app.py`: Call `finalize_verified_promotion()` after `promote_model_for_role()` (`line 2990`) and `select_active_promotion()` (`line 3296`), returning `post_promotion` sync status.
   - Tests: Update `companion/tests/test_canonical_roles.py` for new role/aliases and add a round-trip test parsing `export_thoth_manifest()` output with `0-thoth`'s `load_gateway_config()`.

2. **`agent-harness` (apply in `projects/agent-harness` workspace):**
   - `clients/inference.py`: Replace concrete `model_id` strings in `PANTHEON_ROLE_ROUTES` with `role:<canonical_role_id>@<lane>` selectors (`role:omni_sensory@nvidia_cuda`, `role:router_triage@nvidia_cuda`, `role:coding_worker@rx6800_hip`, `role:deep_reasoner@rx6800_hip`).
   - `pantheon/voice_router.py`: Return HTTP response headers from `_default_http_json` / `_default_http_sse`, capture `x-thoth-resolved-model`, `x-thoth-role`, `x-thoth-config-hash`, and `x-thoth-resolution-source`, and record them in `TraceEvent.metadata`.
   - `tests/test_pantheon_voice_router.py`: Assert `role:*` selectors on outbound requests and provenance header propagation into `x_pantheon_trace`.

## Follow-Up Checklist (Proposal 7 — Out of Scope for This Change)
Remaining hardcoded concrete model strings in `agent-harness` outside `clients/inference.py`:
- `companion-core/registry/policy.yaml`
- `companion-core/registry/workers.yaml`
- `companion-core/tools/dispatch_teddy.py`
- `decision-engine/src/decision_engine/proposer.py`
- `config/model_id_migration.yaml`
- `harnesses/neuro_symbolic/client.py`
- `companion-core/workflows/blocks/local_map_evaluator.py`
- `companion-core/workflows/pipelines/architecture_parity_audit.yaml`
- `companion-core/tools/bakeoff_dispatch.py`
