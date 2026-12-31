"""Local API key store and bearer-token authorization for thoth-gateway."""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import time
from pathlib import Path
from typing import Any

from thoth_gateway.config import get_data_dir

_TRUTHY_ENV = frozenset({"1", "true", "yes", "on"})


def _extract_token(headers: dict[str, str]) -> str:
    lowered = {str(k).lower(): str(v).strip() for k, v in headers.items()}
    auth = lowered.get("authorization") or ""
    if auth:
        if auth.lower().startswith("bearer "):
            return auth[7:].strip()
        return ""
    return lowered.get("x-api-key") or lowered.get("x-studio-service-key") or ""


class KeyStore:
    """File-backed local API key registry with stat-keyed caching."""

    def __init__(self, path: Path | None = None, *, require_keys: bool | None = None) -> None:
        self.path = path or (get_data_dir() / "keys.json")
        if require_keys is None:
            env_req = os.environ.get("THOTH_REQUIRE_AUTH") or os.environ.get("THOTH_ADMIN_MODE") or ""
            self.require_keys = env_req.strip().lower() in _TRUTHY_ENV
        else:
            self.require_keys = bool(require_keys)
        self._cache_stat: tuple[int, int] | None = None
        self._cache_keys: list[dict[str, Any]] = []
        self._cache_corrupt: bool = False

    def _load_state(self) -> tuple[list[dict[str, Any]], bool]:
        try:
            st = self.path.stat()
        except FileNotFoundError:
            self._cache_stat = None
            self._cache_keys = []
            self._cache_corrupt = False
            return [], False
        except OSError:
            return [], True
        stat_key = (int(st.st_mtime_ns), int(st.st_size))
        if self._cache_stat == stat_key:
            return self._cache_keys, self._cache_corrupt
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(data, list):
                self._cache_stat = stat_key
                self._cache_keys = []
                self._cache_corrupt = True
                return [], True
            self._cache_stat = stat_key
            self._cache_keys = data
            self._cache_corrupt = False
            return data, False
        except (OSError, json.JSONDecodeError):
            self._cache_stat = stat_key
            self._cache_keys = []
            self._cache_corrupt = True
            return [], True

    def _load(self) -> list[dict[str, Any]]:
        keys, _corrupt = self._load_state()
        return list(keys)

    def _save(self, keys: list[dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(keys, indent=2) + "\n", encoding="utf-8")
        try:
            st = self.path.stat()
            self._cache_stat = (int(st.st_mtime_ns), int(st.st_size))
            self._cache_keys = list(keys)
            self._cache_corrupt = False
        except OSError:
            self._cache_stat = None

    @staticmethod
    def _hash(token: str) -> str:
        return hashlib.sha256(token.encode("utf-8")).hexdigest()

    def list_keys(self) -> list[dict[str, Any]]:
        return [
            {k: v for k, v in item.items() if k != "token_hash"}
            for item in self._load()
        ]

    def create_key(self, name: str = "default") -> dict[str, Any]:
        keys = self._load()
        key_id = secrets.token_hex(8)
        raw_token = f"sk-thoth-{secrets.token_urlsafe(24)}"
        record = {
            "id": key_id,
            "name": name,
            "prefix": raw_token[:14],
            "token_hash": self._hash(raw_token),
            "created_at": int(time.time()),
        }
        keys.append(record)
        self._save(keys)
        return {**{k: v for k, v in record.items() if k != "token_hash"}, "token": raw_token}

    def rotate_key(self, key_id: str) -> dict[str, Any] | None:
        keys = self._load()
        for item in keys:
            if item.get("id") == key_id:
                raw_token = f"sk-thoth-{secrets.token_urlsafe(24)}"
                item["prefix"] = raw_token[:14]
                item["token_hash"] = self._hash(raw_token)
                item["rotated_at"] = int(time.time())
                self._save(keys)
                return {**{k: v for k, v in item.items() if k != "token_hash"}, "token": raw_token}
        return None

    def delete_key(self, key_id: str) -> bool:
        keys = self._load()
        filtered = [k for k in keys if k.get("id") != key_id]
        if len(filtered) == len(keys):
            return False
        self._save(filtered)
        return True

    def verify_headers(self, headers: dict[str, str], *, is_admin: bool = False) -> bool:
        """Verify Authorization/x-api-key/x-studio-service-key headers.

        Fails closed when ``keys.json`` is corrupt, when ``require_keys`` is enabled,
        or when ``is_admin`` is True and no keys are configured.
        """
        keys, corrupt = self._load_state()
        if corrupt:
            return False
        if not keys:
            if self.require_keys or is_admin:
                return False
            return True
        token = _extract_token(headers)
        if not token:
            return False
        digest = self._hash(token)
        return any(
            isinstance(k.get("token_hash"), str) and hmac.compare_digest(k["token_hash"], digest)
            for k in keys
        )
