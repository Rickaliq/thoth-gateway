"""HTTP, ASGI, cookie, query, HTML, and JSON helper primitives for StudioDataPlane."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from http.cookiejar import DefaultCookiePolicy
from http.cookies import SimpleCookie
from typing import Any, Optional
from urllib.parse import parse_qs, quote, unquote

import httpx

from thoth_gateway.dataplane.cors import cors_headers
from thoth_gateway.dataplane.filters import apply_request_filters

ModelResolver = Callable[[str], Optional["ResolvedModel"]]
CatalogProvider = Callable[[], list[dict]]
Authorizer = Callable[[dict[str, str]], bool]
ModelAuthorizer = Callable[[dict[str, str], str], bool]

# Versionless and aliased route prefixes rewritten before upstream dispatch
# (Studio proxy's stripVersionPrefix/stripAudioAPIPrefix, issue #728).
STRIPPED_ROUTE_PREFIXES = ("/v/", "/audioapi/")

# Cookie holding the inference key for browser navigation of engine UIs,
# which cannot attach Authorization headers to page navigation or asset GETs.
# HttpOnly (page scripts cannot read it), SameSite=Lax (no cross-site POST),
# and it only ever grants GET/HEAD passthrough — never admin or inference.
_UI_COOKIE = "studio_ui_grant"

DEFAULT_MAX_BODY_BYTES = 256 * 1024 * 1024


class NoUpstreamCookieStorage(DefaultCookiePolicy):
    """A reverse proxy forwards caller cookies; it is not a shared browser."""

    def set_ok(self, cookie, request):
        return False


class BodyTooLarge(Exception):
    def __init__(self, limit: int) -> None:
        super().__init__(f"request body exceeds {limit} bytes")
        self.limit = limit


class RequestDisconnected(Exception):
    """The downstream vanished before its request body was complete."""


@dataclass
class ResolvedModel:
    model_id: str
    use_model_name: str | None = None
    filters: dict | None = None
    routing_revision: str | None = None
    engine_id: str | None = None
    request_name: str | None = None
    sampling_defaults: dict[str, Any] | None = None
    thinking_defaults: dict[str, Any] | None = None


def _quota_headers(record):
    return [
        (name.encode(), str(value).encode())
        for name, value in (
            ("x-ratelimit-remaining-requests", record.get("remaining_requests")),
            ("x-ratelimit-remaining-tokens-day", record.get("remaining_daily_tokens")),
            ("x-ratelimit-remaining-tokens-month", record.get("remaining_monthly_tokens")),
        )
        if value is not None
    ]


def _safe_upstream_headers(upstream: httpx.Response, *, drop: tuple[str, ...] = ()) -> list:
    # Strip hop-by-hop headers and the upstream's own CORS headers. The daemon
    # is the only CORS authority (Studio proxy issue #85: duplicated
    # Access-Control-Allow-Origin values break strict clients).
    connection_tokens = {
        token.strip().lower()
        for token in upstream.headers.get("connection", "").split(",")
        if token.strip()
    }
    skip = {
        "content-length",
        "transfer-encoding",
        "connection",
        "keep-alive",
        "proxy-connection",
        "te",
        "trailer",
        "upgrade",
        *connection_tokens,
    }
    skip.update(drop)
    return [
        (key, value)
        for key, value in upstream.headers.multi_items()
        if key.lower() not in skip and not key.lower().startswith("access-control-")
    ]


async def _send_response_start(send: Callable, status: int, headers: list, origin: str) -> None:
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [(key.encode("latin-1"), value.encode("latin-1")) for key, value in headers]
            + cors_headers(origin),
        }
    )


def _is_strict_props(scope: dict[str, Any]) -> bool:
    """Return True when ``?strict=1`` or ``X-Thoth-Strict-Props: 1`` is set."""
    truthy = {"1", "true", "yes", "on"}
    for key, values in parse_qs(scope.get("query_string", b"").decode("latin-1")).items():
        if key.lower() == "strict" and values and values[0].strip().lower() in truthy:
            return True
    for key, value in scope.get("headers", []):
        if key.lower() == b"x-thoth-strict-props":
            return value.decode("latin-1").strip().lower() in truthy
    return False


def _requested_model(scope: dict[str, Any], body: bytes) -> str:
    for key, value in scope.get("headers", []):
        if key.lower() in (b"x-studio-model", b"x-llama-swap-model"):
            return value.decode("utf-8", "replace").strip()
    for key, values in parse_qs(scope.get("query_string", b"").decode("latin-1")).items():
        if key.lower() == "model" and values:
            return values[0].strip()
    payload = _json_body(body)
    return str(payload.get("model") or "").strip()


def _requested_stream(body: bytes) -> bool | None:
    """Return the client's explicit ``stream`` intent, or None when absent."""
    if not body:
        return None
    payload = _json_body(body)
    value = payload.get("stream")
    return value if isinstance(value, bool) else None


def _prepare_body(
    body: bytes,
    resolved: ResolvedModel,
    requested: str,
    *,
    apply_filters: bool = True,
    apply_defaults: bool | None = None,
) -> bytes:
    """Apply Studio proxy filter semantics, model defaults, and useModelName to a JSON body."""
    if not body:
        return body
    payload = _json_body(body)
    if not payload:
        return body
    if apply_filters and resolved.filters:
        payload = apply_request_filters(
            payload, resolved.filters, resolved.request_name or requested
        )
    should_apply_defaults = apply_filters if apply_defaults is None else apply_defaults
    if should_apply_defaults and (resolved.sampling_defaults or resolved.thinking_defaults):
        from thoth_gateway.dataplane.spec_validation import apply_model_defaults

        payload = apply_model_defaults(
            payload,
            sampling_defaults=resolved.sampling_defaults,
            thinking_defaults=resolved.thinking_defaults,
        )
    if resolved.use_model_name and payload.get("model") != resolved.use_model_name:
        payload["model"] = resolved.use_model_name
    elif not payload.get("model"):
        payload["model"] = resolved.model_id
    return json.dumps(payload, separators=(",", ":")).encode()


def _strip_version_prefix(path: str) -> str:
    """Versionless /v/... routes reach the upstream as /... (Studio proxy #728)."""
    if path.startswith("/v/"):
        return path[len("/v") :]
    if path.startswith("/audioapi/"):
        return path[len("/audioapi") :]
    return path


def _model_route(path: str) -> tuple[str, str]:
    prefix = next(
        (
            item
            for item in ("/ui/", "/upstream/", "/audiocpp/", "/comfyui/")
            if path.startswith(item)
        ),
        "",
    )
    if not prefix:
        return "", path
    if prefix in ("/audiocpp/", "/comfyui/"):
        # Fixed-model passthroughs from Studio proxy. Studio has no fixed model;
        # resolve via ?model= or a single registered model in the resolver.
        return "", path[len(prefix) - 1 :]
    rest = path[len(prefix) :]
    encoded_model, separator, suffix = rest.partition("/")
    if not encoded_model:
        return "", path
    return unquote(encoded_model), "/" + suffix if separator else "/"


def _rewrite_html_base(body: bytes, model_id: str) -> bytes:
    """Pin relative UI assets and links to this model's proxy namespace."""
    base = f'<base href="/ui/{quote(model_id, safe="")}/">'.encode()
    lower = body.lower()
    start = lower.find(b"<base ")
    if start >= 0:
        end = lower.find(b">", start)
        if end >= 0:
            return body[:start] + base + body[end + 1 :]
    head = lower.find(b"<head")
    if head >= 0:
        end = lower.find(b">", head)
        if end >= 0:
            return body[: end + 1] + base + body[end + 1 :]
    return base + body


_LANDING = """<!doctype html>
<html><head><meta charset="utf-8"><title>Studio inference proxy</title>
<meta name="viewport" content="width=device-width, initial-scale=1"></head>
<body style="font-family: system-ui, sans-serif; margin: 2rem; max-width: 46rem">
<h1>Studio inference proxy</h1>
<p>This port is served by Studio's native proxy. Engine interfaces appear here
once their model is running.</p>
<p id="auth" hidden>Access keys are enabled. Paste an inference key (stored in
this browser only): <input id="key" type="password" size="40"
autocomplete="off"><button id="save">Save</button></p>
<ul id="models"></ul>
<script>
async function load() {
  const list = document.getElementById('models');
  const auth = document.getElementById('auth');
  const key = localStorage.getItem('studio-proxy-key') || '';
  const url = '/running' + (key ? '?key=' + encodeURIComponent(key) : '');
  let data;
  try {
    const r = await fetch(url);
    if (r.status === 401 || r.status === 403) { auth.hidden = false; return; }
    data = await r.json();
  } catch (e) { return; }
  auth.hidden = true;
  for (const item of data.running || []) {
    const li = document.createElement('li');
    const a = document.createElement('a');
    a.href = '/ui/' + encodeURIComponent(item.model) + '/' +
      (key ? '?key=' + encodeURIComponent(key) : '');
    a.textContent = item.model + ' (' + item.state + ')';
    li.appendChild(a);
    list.appendChild(li);
  }
}
document.getElementById('save').addEventListener('click', () => {
  localStorage.setItem('studio-proxy-key', document.getElementById('key').value.trim());
  document.getElementById('models').innerHTML = '';
  load();
});
load();
</script></body></html>
"""


async def _landing_page(send: Callable, *, origin: str = "") -> None:
    body = _LANDING.encode()
    await send(
        {
            "type": "http.response.start",
            "status": 200,
            "headers": [
                (b"content-type", b"text/html; charset=utf-8"),
                (b"content-length", str(len(body)).encode()),
                *cors_headers(origin),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


async def _read_body(receive: Callable, limit: int = DEFAULT_MAX_BODY_BYTES) -> bytes:
    """Buffer a request body, refusing anything over ``limit`` (Studio proxy 413).

    The cap is enforced while reading, so a hostile Content-Length (or none
    at all) cannot make this coroutine accumulate without bound.
    """
    chunks: list[bytes] = []
    total = 0
    while True:
        message = await receive()
        if message["type"] == "http.disconnect":
            raise RequestDisconnected()
        chunk = message.get("body", b"")
        total += len(chunk)
        if total > limit:
            raise BodyTooLarge(limit)
        chunks.append(chunk)
        if not message.get("more_body", False):
            break
    return b"".join(chunks)


def _query_key(scope: dict[str, Any]) -> str:
    for key, values in parse_qs(scope.get("query_string", b"").decode("latin-1")).items():
        if key.lower() in ("key", "api_key") and values:
            return values[0].strip()
    return ""


def _strip_credential_pairs(query: str) -> str:
    """Drop key/api_key pairs from a raw query string, keeping the rest intact."""
    return "&".join(
        pair
        for pair in query.split("&")
        if pair and pair.partition("=")[0].lower() not in ("key", "api_key")
    )


def _ui_cookie_value(request_headers: dict[str, str]) -> str:
    cookie = SimpleCookie()
    try:
        cookie.load(request_headers.get("cookie", ""))
    except ValueError:
        return ""
    morsel = cookie.get(_UI_COOKIE)
    return morsel.value if morsel else ""


def _ui_cookie_grants(request_headers: dict[str, str], verify_token: Callable[[str], bool]) -> bool:
    """True when the UI grant cookie carries a valid inference key.

    Grants browser navigation (GET/HEAD) only: callers must check the method
    before consulting this, and admin routes never see it.
    """
    value = _ui_cookie_value(request_headers)
    return bool(value and verify_token(value))


async def _redirect_with_ui_cookie(
    send: Callable, scope: dict[str, Any], key: str, origin: str
) -> None:
    """Set the UI grant cookie and re-enter the path with ?key= stripped."""
    query = _strip_credential_pairs(scope.get("query_string", b"").decode("latin-1"))
    location = scope.get("path", "/")
    if query:
        location += "?" + query
    await send(
        {
            "type": "http.response.start",
            "status": 302,
            "headers": [
                (b"location", location.encode("latin-1")),
                (
                    b"set-cookie",
                    (
                        f"{_UI_COOKIE}={quote(key, safe='')}; Path=/ui/{quote(_model_route(scope.get('path', '/'))[0], safe='')}/; HttpOnly; SameSite=Lax"
                    ).encode("latin-1"),
                ),
                (b"content-length", b"0"),
                *cors_headers(origin),
            ],
        }
    )
    await send({"type": "http.response.body", "body": b""})


def _json_body(body: bytes) -> dict:
    if not body:
        return {}
    try:
        payload = json.loads(body)
    except (ValueError, UnicodeDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


async def _json_response(
    send: Callable,
    status: int,
    payload: Any,
    *,
    origin: str = "",
    extra_headers: list | None = None,
) -> None:
    body = json.dumps(payload, separators=(",", ":")).encode()
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
                *(extra_headers or []),
                *cors_headers(origin),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


async def _late_error(
    send: Callable,
    status: int,
    detail: str,
    started: bool = True,
    *,
    thoth_meta: dict[str, Any] | None = None,
    is_sse: bool = False,
) -> None:
    # Never attempt a second response-start after streaming headers were sent.
    if started:
        if is_sse and thoth_meta is not None:
            meta_event = (
                b"data: "
                + json.dumps({"thoth_meta": thoth_meta}, separators=(",", ":")).encode("utf-8")
                + b"\n\n"
            )
            await send({"type": "http.response.body", "body": meta_event, "more_body": True})
        await send({"type": "http.response.body", "body": b"", "more_body": False})
    else:
        payload: dict[str, Any] = {"error": detail}
        if thoth_meta is not None:
            payload["thoth_meta"] = thoth_meta
        await _json_response(send, status, payload)
