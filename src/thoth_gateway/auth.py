"""Local API key store and bearer-token authorization for thoth-gateway."""
from __future__ import annotations

import hashlib
import json
import secrets
import time
from pathlib import Path
from typing import Any

from thoth_gateway.config import get_data_dir


class KeyStore:
    """File-backed local API key registry."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or (get_data_dir() / "keys.json")

    def _load(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except (OSError, json.JSONDecodeError):
            return []

    def _save(self, keys: list[dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(keys, indent=2) + "\n", encoding="utf-8")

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

    def verify_headers(self, headers: dict[str, str]) -> bool:
        """Allow all local requests when no keys are configured; otherwise require a valid bearer token."""
        keys = self._load()
        if not keys:
            return True
        auth = headers.get("authorization") or headers.get("Authorization") or ""
        if not auth.lower().startswith("bearer "):
            return False
        token = auth[7:].strip()
        digest = self._hash(token)
        return any(k.get("token_hash") == digest for k in keys)
