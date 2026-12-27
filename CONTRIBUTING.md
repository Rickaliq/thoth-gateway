# Contributing to thoth-gateway

Thank you for contributing!

## Development Setup

```bash
uv sync --extra dev
uv run pytest
uv run ruff check
```

## Boundaries & Standards

1. **No personal paths or credentials:** Keep all source code, manifests, docs, and test fixtures generic and environment-agnostic. Never commit secrets, tokens, or private keys.
2. **Versioning & Changelog:** `pyproject.toml` is the single source of truth for the package version. Update `CHANGELOG.md` (Keep a Changelog 1.1.0) in the same PR as user-facing changes, keeping `## [Unreleased]` at the top.
3. **Pull Requests:** Ensure CI (`ruff check` and `pytest`) passes before merging.
