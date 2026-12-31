"""Compatibility discovery routes and live engine inspection for StudioDataPlane."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import Any
from urllib.parse import unquote

import httpx

from thoth_gateway.dataplane.compat import (
    find_model,
    llama_props,
    lmstudio_models,
    ollama_show,
    ollama_tags,
    openai_model,
    openai_model_list,
    version_payload,
)
from thoth_gateway.dataplane.http_helpers import (
    BodyTooLarge,
    ResolvedModel,
    _is_strict_props,
    _json_body,
    _json_response,
    _read_body,
    _requested_model,
    _strip_credential_pairs,
)

# Server-wide discovery routes common clients probe before they choose an
# engine protocol. They are answered by Studio (or a running engine that owns
# the route) instead of being resolved as an inference model.
_COMPAT_DISCOVERY_PATHS = frozenset(
    {"/version", "/props", "/v1/props", "/api/tags", "/api/v1/models"}
)
_COMPAT_MODEL_PREFIX = "/v1/models/"


async def handle_compat_route(
    dp: Any,
    send: Callable,
    receive: Callable,
    scope: dict[str, Any],
    method: str,
    path: str,
    origin: str,
) -> bool:
    """Answer server-wide discovery routes common clients probe.

    These routes do not identify a model in their path. Studio renders them
    from the catalog so a discovery probe never cold-starts an engine. The
    two routes an engine may own (``/props`` and ``/version``) are first
    forwarded to an already-running model; when that engine answers 404/405
    or returns a non-JSON body the proxy synthesizes the compatibility
    shape instead.
    """
    if path == "/api/show":
        if method != "POST":
            return False
        try:
            payload = _json_body(await _read_body(receive, 1_048_576))
        except BodyTooLarge as exc:
            await _json_response(send, 413, {"error": str(exc)}, origin=origin)
            return True
        rows = dp._permitted_catalog(scope.get("studio.identity") or {})
        name = str(payload.get("name") or payload.get("model") or "").strip()
        row = find_model(rows, name)
        if row is None:
            await _json_response(
                send, 404, {"error": f"model '{name}' not found"}, origin=origin
            )
        else:
            await _json_response(send, 200, ollama_show(row), origin=origin)
        return True

    if path.startswith(_COMPAT_MODEL_PREFIX):
        if method not in ("GET", "HEAD"):
            return False
        requested = unquote(path[len(_COMPAT_MODEL_PREFIX) :]).strip("/")
        rows = dp._permitted_catalog(scope.get("studio.identity") or {})
        row = find_model(rows, requested)
        if row is None:
            await _json_response(
                send,
                404,
                {
                    "error": {
                        "message": f"model '{requested}' not found",
                        "type": "invalid_request_error",
                        "param": None,
                        "code": "model_not_found",
                    }
                },
                origin=origin,
            )
        else:
            await _json_response(
                send, 200, openai_model(row, response_id=requested), origin=origin
            )
        return True

    if path == "/slots" and method in ("GET", "HEAD"):
        return await dp._handle_strict_slots(send, scope, method, origin)

    if path not in _COMPAT_DISCOVERY_PATHS or method not in ("GET", "HEAD"):
        return False

    identity = scope.get("studio.identity") or {}
    rows = dp._permitted_catalog(identity)
    if path == "/api/tags":
        await _json_response(send, 200, ollama_tags(rows), origin=origin)
        return True
    if path == "/api/v1/models":
        running = {
            str(item.get("model") or "")
            for item in dp.registry.snapshot()
            if item.get("state") == "ready"
        }
        await _json_response(send, 200, lmstudio_models(rows, running), origin=origin)
        return True

    if path == "/version":
        row, _rows = await dp._compat_model(scope)
        payload = await dp._compat_engine_json(method, path, row)
        await _json_response(send, 200, payload or version_payload(), origin=origin)
        return True
    if path in ("/props", "/v1/props"):
        strict = _is_strict_props(scope)
        if strict:
            target_id, _row, running_ids, reason = dp._select_live_compat_target(scope)
            if reason == "ambiguous":
                await _json_response(
                    send,
                    409,
                    {
                        "error": "Multiple models are running; specify ?model=<id> for strict /props.",
                        "code": "ambiguous_model",
                        "running": sorted(running_ids),
                        "source": "unavailable",
                    },
                    origin=origin,
                    extra_headers=[(b"x-thoth-props-source", b"unavailable")],
                )
                return True
            if not target_id or reason != "ok":
                await _json_response(
                    send,
                    503,
                    {
                        "error": f"No ready engine available for /props ({reason}).",
                        "code": "engine_not_ready",
                        "model_id": target_id or None,
                        "source": "unavailable",
                    },
                    origin=origin,
                    extra_headers=[(b"x-thoth-props-source", b"unavailable")],
                )
                return True
            payload, err = await dp._query_engine_json(method, path, target_id, require_dict=True)
            if payload is None and path == "/v1/props" and err == "upstream returned HTTP 404":
                payload, err = await dp._query_engine_json(method, "/props", target_id, require_dict=True)
            if payload is None:
                await _json_response(
                    send,
                    503,
                    {
                        "error": err or f"Engine '{target_id}' did not return live /props.",
                        "code": "upstream_props_error",
                        "model_id": target_id,
                        "source": "unavailable",
                    },
                    origin=origin,
                    extra_headers=[(b"x-thoth-props-source", b"unavailable")],
                )
                return True
            live_payload = {**payload, "source": "live"}
            await _json_response(
                send,
                200,
                live_payload,
                origin=origin,
                extra_headers=[(b"x-thoth-props-source", b"live")],
            )
            return True

        target_id, _row, _running_ids, reason = dp._select_live_compat_target(scope)
        if target_id and reason == "ok":
            payload, err = await dp._query_engine_json(method, path, target_id, require_dict=True)
            if payload is None and path == "/v1/props" and err == "upstream returned HTTP 404":
                payload, err = await dp._query_engine_json(method, "/props", target_id, require_dict=True)
            if payload is not None:
                live_payload = {**payload, "source": "live"}
                await _json_response(
                    send,
                    200,
                    live_payload,
                    origin=origin,
                    extra_headers=[(b"x-thoth-props-source", b"live")],
                )
                return True

        row, _rows = await dp._compat_model(scope)
        payload = await dp._compat_engine_json(method, path, row)
        if payload is None and path == "/v1/props":
            payload = await dp._compat_engine_json(method, "/props", row)
        if payload is not None:
            live_payload = {**payload, "source": "live"}
            await _json_response(
                send,
                200,
                live_payload,
                origin=origin,
                extra_headers=[(b"x-thoth-props-source", b"live")],
            )
            return True
        synthetic_payload = llama_props(row)
        synthetic_payload["source"] = "synthetic"
        await _json_response(
            send,
            200,
            synthetic_payload,
            origin=origin,
            extra_headers=[(b"x-thoth-props-source", b"synthetic")],
        )
        return True
    return False


def select_live_compat_target(
    dp: Any, scope: dict[str, Any]
) -> tuple[str | None, dict | None, set[str], str]:
    """Resolve an already-running model without spawning for strict /props or /slots."""
    identity = scope.get("studio.identity") or {}
    allowed = set(identity.get("models") or [])
    rows = dp._permitted_catalog(identity)
    running_items = [
        item
        for item in dp.registry.snapshot()
        if item.get("state") not in ("failed", "stopped")
        and item.get("model")
        and (not allowed or str(item.get("model")) in allowed)
    ]
    running_ids = {str(item.get("model") or "") for item in running_items}
    requested = _requested_model(scope, b"")
    if requested:
        row = find_model(rows, requested)
        if row is not None:
            target_id = str(row.get("id") or "")
            return target_id, dict(row), running_ids, "ok" if target_id in running_ids else "not_ready"
        if requested in running_ids:
            return requested, None, running_ids, "ok"
        # Try non-spawning alias resolution without leaking thread-local headers.
        from thoth_gateway.runtime.dynamic_resolver import (
            LAST_RESOLUTION_ERROR,
            LAST_RESOLVED_PROVENANCE,
        )

        ptok = LAST_RESOLVED_PROVENANCE.set(None)
        etok = LAST_RESOLUTION_ERROR.set(None)
        try:
            resolved = dp.resolve_model(requested)
        except Exception:
            resolved = None
        finally:
            LAST_RESOLUTION_ERROR.reset(etok)
            LAST_RESOLVED_PROVENANCE.reset(ptok)
        if resolved is not None and (not allowed or resolved.model_id in allowed):
            target_id = resolved.model_id
            row = find_model(rows, target_id)
            return target_id, dict(row) if row else None, running_ids, (
                "ok" if target_id in running_ids else "not_ready"
            )
        return requested, None, running_ids, "not_found"
    if len(running_ids) == 1:
        only_id = next(iter(running_ids))
        row = find_model(rows, only_id)
        return only_id, dict(row) if row else None, running_ids, "ok"
    if len(running_ids) > 1:
        return None, None, running_ids, "ambiguous"
    return None, None, running_ids, "not_ready"


async def query_engine_json(
    dp: Any,
    method: str,
    path: str,
    model_id: str,
    *,
    require_dict: bool = False,
    timeout: float = 5.0,
) -> tuple[Any | None, str | None]:
    """Query an already-ready engine for JSON; never cold-start."""
    active_fn = getattr(dp.registry, "active", None)
    generation = active_fn(model_id) if callable(active_fn) and model_id else None
    if generation is None or not getattr(generation, "ready", False):
        return None, f"engine '{model_id}' is not ready"
    try:
        response = await dp.client.request(
            method,
            generation.upstream + path,
            headers={"accept": "application/json", "x-studio-model": model_id},
            timeout=timeout,
        )
    except httpx.HTTPError as exc:
        return None, f"{type(exc).__name__}: {exc}"
    if response.status_code != 200:
        return None, f"upstream returned HTTP {response.status_code}"
    if "json" not in response.headers.get("content-type", "").lower():
        return None, "upstream returned non-JSON content-type"
    try:
        payload = response.json()
    except ValueError:
        return None, "upstream returned invalid JSON"
    if require_dict and not isinstance(payload, dict):
        return None, "upstream returned non-object JSON"
    if not isinstance(payload, (dict, list)):
        return None, "upstream returned unsupported JSON value"
    return payload, None


async def handle_strict_slots(
    dp: Any,
    send: Callable,
    scope: dict[str, Any],
    method: str,
    origin: str,
) -> bool:
    target_id, _row, running_ids, reason = dp._select_live_compat_target(scope)
    if reason == "ambiguous":
        await _json_response(
            send,
            409,
            {
                "error": "Multiple models are running; specify ?model=<id> for strict /slots.",
                "code": "ambiguous_model",
                "running": sorted(running_ids),
                "source": "unavailable",
            },
            origin=origin,
            extra_headers=[(b"x-thoth-props-source", b"unavailable")],
        )
        return True
    if not target_id or reason != "ok":
        await _json_response(
            send,
            503,
            {
                "error": f"No ready engine available for /slots ({reason}).",
                "code": "engine_not_ready",
                "model_id": target_id or None,
                "source": "unavailable",
            },
            origin=origin,
            extra_headers=[(b"x-thoth-props-source", b"unavailable")],
        )
        return True
    query_pairs = [
        pair
        for pair in _strip_credential_pairs(scope.get("query_string", b"").decode("latin-1")).split("&")
        if pair and pair.partition("=")[0].lower() not in ("strict", "model")
    ]
    upstream_path = "/slots" + (("?" + "&".join(query_pairs)) if query_pairs else "")
    payload, err = await dp._query_engine_json(method, upstream_path, target_id, require_dict=False)
    if payload is None:
        await _json_response(
            send,
            503,
            {
                "error": err or f"Engine '{target_id}' did not return live /slots.",
                "code": "upstream_slots_error",
                "model_id": target_id,
                "source": "unavailable",
            },
            origin=origin,
            extra_headers=[(b"x-thoth-props-source", b"unavailable")],
        )
        return True
    await _json_response(
        send,
        200,
        payload,
        origin=origin,
        extra_headers=[(b"x-thoth-props-source", b"live")],
    )
    return True


def extract_declared_fit(
    *specs: Any,
    direct_value: Any = None,
) -> bool | None:
    """Extract declared ``--fit`` mode from a boolean, argv list, or launch spec mapping."""
    if isinstance(direct_value, bool):
        return direct_value
    for cand_spec in specs:
        if isinstance(cand_spec, (list, tuple)):
            toks = [str(t) for t in cand_spec]
            for idx, tok in enumerate(toks):
                if tok == "--fit" and idx + 1 < len(toks):
                    return toks[idx + 1].strip().lower() in {"on", "true", "1", "auto"}
                if tok.startswith("--fit="):
                    return tok.split("=", 1)[1].strip().lower() in {"on", "true", "1", "auto"}
            continue
        if not isinstance(cand_spec, dict):
            continue
        fit_val = cand_spec.get("fit")
        if isinstance(fit_val, bool):
            return fit_val
        if isinstance(fit_val, str) and fit_val.strip().lower() in {"on", "true", "1", "auto"}:
            return True
        if isinstance(fit_val, str) and fit_val.strip().lower() in {"off", "false", "0"}:
            return False
        for key in ("extra_args", "argv", "cmd"):
            extra = cand_spec.get(key)
            if isinstance(extra, (list, tuple)):
                parsed = extract_declared_fit(extra)
                if parsed is not None:
                    return parsed
    return None


async def handle_runtime_config(
    dp: Any,
    send: Callable,
    scope: dict[str, Any],
    raw_model_id: str,
    origin: str,
) -> bool:
    """Return live launched config + props/slots without ever spawning an engine."""
    from thoth_gateway.dataplane.registry import redact_runtime_env
    from thoth_gateway.runtime.dynamic_resolver import (
        LAST_RESOLUTION_ERROR,
        LAST_RESOLVED_PROVENANCE,
    )

    identity = scope.get("studio.identity") or {}
    allowed = set(identity.get("models") or [])
    rows = dp._permitted_catalog(identity)

    canonical_id = raw_model_id
    ptok = LAST_RESOLVED_PROVENANCE.set(None)
    etok = LAST_RESOLUTION_ERROR.set(None)
    try:
        resolved = dp.resolve_model(raw_model_id)
    except Exception:
        resolved = None
    finally:
        LAST_RESOLUTION_ERROR.reset(etok)
        LAST_RESOLVED_PROVENANCE.reset(ptok)

    if resolved is not None and getattr(resolved, "model_id", None):
        canonical_id = str(resolved.model_id)

    row = find_model(rows, canonical_id) or find_model(rows, raw_model_id)
    if row is not None and row.get("id"):
        canonical_id = str(row["id"])

    if allowed and canonical_id not in allowed:
        await _json_response(
            send,
            403,
            {"ok": False, "error": "Key is not permitted for this model."},
            origin=origin,
        )
        return True

    gen_fn = getattr(dp.registry, "generation", None)
    active_fn = getattr(dp.registry, "active", None)
    generation = (
        gen_fn(canonical_id)
        if callable(gen_fn)
        else (active_fn(canonical_id) if callable(active_fn) else None)
    )
    spec_override = (
        dp.registry.get_spec_override(canonical_id)
        if hasattr(dp.registry, "get_spec_override")
        else None
    )

    if generation is None and row is None and spec_override is None:
        await _json_response(
            send,
            404,
            {"ok": False, "error": f"model '{raw_model_id}' not found"},
            origin=origin,
        )
        return True

    described: dict[str, Any] = {}
    if generation is not None and hasattr(dp.registry, "describe"):
        described = dp.registry.describe(generation)
    state = str(described.get("state") or ("ready" if (generation is not None and getattr(generation, "ready", False)) else "stopped"))
    ready = bool(described.get("ready", generation is not None and getattr(generation, "ready", False)))
    pid = described.get("pid") if generation is not None else None
    port = described.get("port") if generation is not None else None

    override_ls = (spec_override or {}).get("launch_spec") or {}
    row_dict = dict(row) if row is not None else {}

    argv = list(getattr(generation, "launched_argv", None) or []) if generation is not None else None
    env_raw = dict(getattr(generation, "launched_env", None) or {}) if generation is not None else {}
    env_redacted = redact_runtime_env(env_raw) if env_raw else {}
    env_unset = list(getattr(generation, "launched_env_unset", None) or []) if generation is not None else []

    revision = str(getattr(generation, "revision", "") or "") if generation is not None else ""
    config_sha256 = str(
        (getattr(generation, "config_sha256", "") if generation is not None else "")
        or (spec_override or {}).get("config_sha256")
        or row_dict.get("config_sha256")
        or (revision if revision not in ("manifest", "override") else "")
        or ""
    )
    engine_id = str(
        (getattr(generation, "engine_id", "") if generation is not None else "")
        or override_ls.get("engine_id")
        or row_dict.get("engine_id")
        or row_dict.get("engine")
        or ""
    )
    hardware_id = str(
        (getattr(generation, "hardware_id", "") if generation is not None else "")
        or override_ls.get("hardware_id")
        or row_dict.get("hardware_id")
        or ""
    )
    canonical_role_id = str(
        (getattr(generation, "canonical_role_id", "") if generation is not None else "")
        or override_ls.get("canonical_role_id")
        or row_dict.get("canonical_role_id")
        or ""
    )
    device = (
        (getattr(generation, "device", "") if generation is not None else "")
        or (
            dp.registry.get_active_gpu_target(canonical_id)
            if hasattr(dp.registry, "get_active_gpu_target")
            else ""
        )
        or None
    )
    ttl_seconds = getattr(generation, "ttl_seconds", None) if generation is not None else None

    props_data: dict[str, Any] | None = None
    props_error: str | None = None
    slots_data: Any | None = None
    slots_error: str | None = None
    if ready and generation is not None:
        import time as _time

        cache = getattr(dp, "_runtime_probe_cache", None)
        if not isinstance(cache, dict):
            cache = {}
            dp._runtime_probe_cache = cache
        cache_key = (canonical_id, getattr(getattr(generation, "process", None), "pid", None))
        cache_ttl = float(getattr(dp, "runtime_probe_cache_ttl", 2.0) or 0.0)
        cached = cache.get(cache_key)
        now = _time.monotonic()
        if cached is not None and cache_ttl > 0 and (now - cached[0]) < cache_ttl:
            props_data, props_error, slots_data, slots_error = cached[1]
        else:
            (raw_props, props_error), (slots_data, slots_error) = await asyncio.gather(
                dp._query_engine_json("GET", "/props", canonical_id, require_dict=True, timeout=3.0),
                dp._query_engine_json("GET", "/slots", canonical_id, require_dict=False, timeout=3.0),
            )
            if raw_props is not None:
                props_data = {**raw_props, "source": "live"}
            if cache_ttl > 0:
                if len(cache) > 64:
                    cache.clear()
                cache[cache_key] = (now, (props_data, props_error, slots_data, slots_error))
    else:
        props_error = f"engine_not_ready:{state}"
        slots_error = f"engine_not_ready:{state}"

    lc = getattr(dp, "layer_controller", None)
    available_presets = list(lc.available_presets) if lc is not None else None
    harness_version: str | None = None
    harness_config_sha256: str | None = None
    layer_preset: str | None = None
    layers_active: list[str] | None = None
    has_model_filters = bool((resolved is not None and getattr(resolved, "filters", None)) or row_dict.get("filters"))
    prov_extra_headers: list[tuple[bytes, bytes]] = []
    if lc is not None:
        try:
            eff_settings, layer_preset = lc.resolve_for_headers(scope.get("headers"))
        except ValueError as exc:
            await _json_response(
                send,
                400,
                {"ok": False, "error": str(exc), "code": "invalid_layer_header"},
                origin=origin,
            )
            return True
        if hasattr(lc, "harness_identity"):
            harness_version, harness_config_sha256 = lc.harness_identity(eff_settings)
        layers_active = lc.active_layer_names(eff_settings, has_request_filters=has_model_filters)
        prov_map = lc.provenance_headers(
            eff_settings,
            layer_preset,
            harness_version=harness_version,
            harness_sha256=harness_config_sha256,
            has_request_filters=has_model_filters,
        )
        from thoth_gateway.layers import LAST_LAYER_PROVENANCE

        LAST_LAYER_PROVENANCE.set(prov_map)
        prov_extra_headers = [
            (k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in prov_map.items()
        ]

    sampling_defaults = dict(
        (getattr(generation, "sampling_defaults", None) if generation is not None else None)
        or (spec_override or {}).get("sampling_defaults")
        or override_ls.get("sampling_defaults")
        or row_dict.get("sampling_defaults")
        or {}
    )
    thinking_defaults = dict(
        (getattr(generation, "thinking_defaults", None) if generation is not None else None)
        or (spec_override or {}).get("thinking_defaults")
        or override_ls.get("thinking_defaults")
        or row_dict.get("thinking_defaults")
        or {}
    )
    eff_conc_fn = getattr(dp.registry, "effective_per_model_concurrency", None)
    per_model_concurrency = (
        eff_conc_fn(canonical_id)
        if callable(eff_conc_fn)
        else getattr(dp.registry, "per_model_concurrency", None)
    )

    declared_fit = extract_declared_fit(
        override_ls,
        row_dict.get("launch_spec"),
        row_dict,
        direct_value=row_dict.get("declared_fit"),
    )

    from thoth_gateway.dataplane.stream_guards import compute_context_slot_metrics

    effective_argv = argv
    used_override_argv = False
    if not effective_argv and isinstance(override_ls, dict):
        for key in ("cmd", "argv", "args", "extra_args"):
            cand = override_ls.get(key)
            if isinstance(cand, (list, tuple)) and cand:
                effective_argv = [str(tok) for tok in cand]
                used_override_argv = True
                break

    slot_info = compute_context_slot_metrics(
        argv=effective_argv,
        props=props_data,
        slots=slots_data if isinstance(slots_data, list) else None,
        row=row_dict,
    )
    if used_override_argv and slot_info.get("ctx_per_slot_source") == "argv":
        slot_info["ctx_per_slot_source"] = "spec_override"

    res_source = "live_process" if (state == "running" and ready) else ("spec_override" if used_override_argv else "catalog_or_manifest")
    prov_extra_headers.append((b"x-thoth-resolution-source", res_source.encode("latin-1")))
    try:
        from thoth_gateway.runtime.dynamic_resolver import LAST_RESOLVED_PROVENANCE

        LAST_RESOLVED_PROVENANCE.set({"source": res_source, "model_id": canonical_id})
    except Exception as exc:
        logging.getLogger(__name__).warning("Failed to record LAST_RESOLVED_PROVENANCE for %s: %s", canonical_id, exc)

    await _json_response(
        send,
        200,
        {
            "ok": True,
            "source": res_source,
            "resolution_source": res_source,
            "model_id": canonical_id,
            "state": state,
            "ready": ready,
            "pid": pid,
            "port": port,
            "argv": argv,
            "env": env_redacted,
            "env_unset": env_unset,
            "config_sha256": config_sha256,
            "revision": revision,
            "device": device,
            "engine_id": engine_id,
            "hardware_id": hardware_id,
            "canonical_role_id": canonical_role_id,
            "ttl_seconds": ttl_seconds,
            **({"ctx_size": slot_info["ctx_size"]} if slot_info["ctx_size"] is not None else {}),
            **({"parallel": slot_info["parallel"]} if slot_info["parallel"] is not None else {}),
            **({"ctx_per_slot": slot_info["ctx_per_slot"]} if slot_info["ctx_per_slot"] is not None else {}),
            **(
                {"ctx_per_slot_source": slot_info["ctx_per_slot_source"]}
                if slot_info["ctx_per_slot_source"] is not None
                else {}
            ),
            **(
                {"max_output_tokens": slot_info["max_output_tokens"]}
                if slot_info["max_output_tokens"] is not None
                else {}
            ),
            **({"declared_fit": declared_fit} if declared_fit is not None else {}),
            **({"available_presets": available_presets} if available_presets is not None else {}),
            **({"layer_preset": layer_preset} if layer_preset is not None else {}),
            **({"layers_active": layers_active} if layers_active is not None else {}),
            **({"harness_version": harness_version} if harness_version is not None else {}),
            **({"harness_config_sha256": harness_config_sha256} if harness_config_sha256 is not None else {}),
            "max_turn_wall_seconds": getattr(dp, "max_turn_wall_seconds", None),
            "stream_idle_timeout_seconds": getattr(dp, "stream_idle_timeout", None),
            "default_output_tokens": getattr(dp, "default_output_tokens", None),
            "per_model_concurrency": per_model_concurrency,
            "loop_flag_enabled": getattr(dp, "loop_flag_enabled", None),
            "sampling_defaults": sampling_defaults,
            "thinking_defaults": thinking_defaults,
            "props": props_data,
            "props_error": props_error,
            "slots": slots_data,
            "slots_error": slots_error,
        },
        origin=origin,
        extra_headers=prov_extra_headers or None,
    )
    return True


def resolve_override_or_active(dp: Any, model_id: str) -> ResolvedModel | None:
    """Resolve a model from spec overrides or active registry state."""
    spec_override = (
        dp.registry.get_spec_override(model_id)
        if hasattr(dp.registry, "get_spec_override")
        else None
    )
    active_gen = dp.registry.active(model_id)
    if isinstance(spec_override, dict) or active_gen is not None:
        ls = (spec_override or {}).get("launch_spec") or {}
        sampling_defaults = dict(
            (spec_override or {}).get("sampling_defaults")
            or ls.get("sampling_defaults")
            or (getattr(active_gen, "sampling_defaults", None) if active_gen is not None else None)
            or {}
        )
        thinking_defaults = dict(
            (spec_override or {}).get("thinking_defaults")
            or ls.get("thinking_defaults")
            or (getattr(active_gen, "thinking_defaults", None) if active_gen is not None else None)
            or {}
        )
        return ResolvedModel(
            model_id=model_id,
            routing_revision=str((spec_override or {}).get("config_sha256") or "override"),
            engine_id=str(ls.get("engine_id") or "llama_cpp"),
            sampling_defaults=sampling_defaults or None,
            thinking_defaults=thinking_defaults or None,
        )
    return None


async def compat_model(dp: Any, scope: dict[str, Any]) -> tuple[dict | None, list[dict]]:
    """Select the model a model-less discovery route describes.

    Explicit ``?model=`` wins, then the routing default, then the single
    registered/running model. Ambiguous multi-model servers return ``None``
    and render a server-wide payload.
    """
    rows = dp._permitted_catalog(scope.get("studio.identity") or {})
    requested = _requested_model(scope, b"")
    if requested:
        return find_model(rows, requested), rows
    if len(rows) == 1:
        return rows[0], rows
    resolved = None
    try:
        if dp.resolve_in_executor:
            resolved = await asyncio.to_thread(dp.resolve_model, "")
        else:
            resolved = dp.resolve_model("")
    except Exception:
        resolved = None
    if resolved is not None:
        row = find_model(rows, resolved.model_id)
        if row is not None:
            return row, rows
    running = {
        str(item.get("model") or "")
        for item in dp.registry.snapshot()
        if item.get("state") not in ("failed", "stopped")
    }
    if len(running) == 1:
        row = find_model(rows, next(iter(running)))
        if row is not None:
            return row, rows
    return None, rows


async def compat_engine_json(
    dp: Any, method: str, path: str, row: dict | None
) -> dict | None:
    """Return a running engine's JSON answer for a model-less discovery route.

    Only an already-ready generation is consulted. A discovery probe must
    not load a model, and a failed/absent engine falls back to Studio's
    synthesized compatibility payload.
    """
    if not row:
        return None
    model_id = str(row.get("id") or "")
    active = getattr(dp.registry, "active", None)
    generation = active(model_id) if active and model_id else None
    if generation is None or not getattr(generation, "ready", False):
        return None
    try:
        response = await dp.client.request(
            method,
            generation.upstream + path,
            headers={"accept": "application/json", "x-studio-model": model_id},
            timeout=5.0,
        )
    except httpx.HTTPError:
        return None
    if response.status_code != 200:
        return None
    if "json" not in response.headers.get("content-type", "").lower():
        return None
    try:
        payload = response.json()
    except ValueError:
        return None
    return payload if isinstance(payload, dict) else None


def permitted_catalog(dp: Any, identity: dict | None = None) -> list[dict]:
    rows = list(dp.catalog() if dp.catalog else [])
    allowed = set((identity or {}).get("models") or [])
    if not allowed:
        return rows
    permitted = set()
    for row in rows:
        model_id = str(row.get("id") or "")
        if model_id in allowed:
            permitted.add(model_id)
            permitted.update(str(alias) for alias in (row.get("aliases") or []))
    return [row for row in rows if str(row.get("id") or "") in permitted]


def catalog_payload(dp: Any, identity: dict | None = None) -> dict | None:
    if dp.catalog is None:
        return None
    return openai_model_list(dp._permitted_catalog(identity))
