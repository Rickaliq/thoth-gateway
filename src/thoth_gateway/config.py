"""Gateway configuration and data directory resolution."""
from __future__ import annotations

import os
from pathlib import Path

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 18380

VALID_ENGINE_IDS: frozenset[str] = frozenset({
    "llama_cpp",
    "ik_llama",
    "ik_llama_cpp",
    "ik_llama_hip",
    "unsloth_llama",
    "unsloth_llama_rocm",
    "llama_rocm_rdna_boosts",
    "llama_cuda_sm61",
    "bonsai",
    "koboldcpp",
    "maya_ik2",
    "moe4all",
    "strata",
    "vllm",
    "sglang",
    "audio_cpp",
})


def get_data_dir() -> Path:
    """Return the gateway runtime data directory."""
    raw = (
        os.environ.get("THOTH_DATA_DIR")
        or os.environ.get("STUDIO_DATA_DIR")
        or str(Path.home() / ".local" / "share" / "thoth-gateway")
    )
    path = Path(raw).expanduser().resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path
