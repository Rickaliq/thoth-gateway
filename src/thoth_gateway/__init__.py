"""thoth-gateway: Single-port local AI model-serving gateway."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("thoth-gateway")
except PackageNotFoundError:  # pragma: no cover - uninstalled source tree fallback
    __version__ = "0.7.0"

__all__ = ["__version__"]
