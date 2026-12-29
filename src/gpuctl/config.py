"""Defaults and environment-based configuration."""

from __future__ import annotations

import os

DEFAULT_HOST = "csn@pcdh"
ENV_HOST = "GPU_HOST"


def resolve_host(host: str | None) -> str:
    """Pick the SSH target: explicit --host > $GPU_HOST > default."""
    if host:
        return host
    env = os.environ.get(ENV_HOST, "").strip()
    return env or DEFAULT_HOST
