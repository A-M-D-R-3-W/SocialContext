"""Configure the runtime environment used by the social-context pipeline."""

from __future__ import annotations

import os
from pathlib import Path


def gp_configure_runtime(workdir: Path) -> Path:
    """Set cache environment defaults, change cwd, and return the cache root."""
    cache_root = workdir / ".cache"
    os.environ.setdefault("HF_HOME", str(cache_root / "huggingface"))
    os.environ.setdefault("YOLO_CONFIG_DIR", str(cache_root / "ultralytics"))
    os.environ.setdefault("MPLCONFIGDIR", str(cache_root / "matplotlib"))
    os.chdir(workdir)
    return cache_root
