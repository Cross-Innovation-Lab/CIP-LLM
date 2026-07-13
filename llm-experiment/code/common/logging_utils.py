"""Logging helper: every CLI entry point calls `configure_logging` once.

Logs are written to `outs/logs/<name>_<timestamp>.log` and mirrored to stderr.
"""
from __future__ import annotations

import logging
import sys
from datetime import datetime
from pathlib import Path

from .paths import LOGS_DIR

_CONFIGURED = False


def configure_logging(name: str, level: int = logging.INFO, log_dir: Path | None = None) -> Path:
    global _CONFIGURED
    log_dir = log_dir or LOGS_DIR
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = log_dir / f"{name}_{stamp}.log"

    fmt = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    root = logging.getLogger()
    if _CONFIGURED:
        return log_path
    root.setLevel(level)
    root.handlers.clear()

    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(logging.Formatter(fmt))
    root.addHandler(fh)

    sh = logging.StreamHandler(sys.stderr)
    sh.setFormatter(logging.Formatter(fmt))
    root.addHandler(sh)

    _CONFIGURED = True
    logging.getLogger(__name__).info("logging to %s", log_path)
    return log_path
