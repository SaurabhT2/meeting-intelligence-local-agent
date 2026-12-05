"""Process-wide logging for the worker: console + rotating worker.log; engine logs in transcribe.log."""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

from transcription.logging_utils import setup_logging as setup_engine_logging

_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s:%(lineno)d | %(message)s"
_NOISY = ("httpx", "httpcore", "urllib3", "hpack", "huggingface_hub")


def configure_logging(log_dir: Path, level: str) -> None:
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)  # handlers decide what is shown
    for handler in list(root.handlers):
        root.removeHandler(handler)

    console = logging.StreamHandler(sys.stdout)
    console.setLevel(level.upper())
    console.setFormatter(logging.Formatter(_FORMAT))
    root.addHandler(console)

    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            log_dir / "worker.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8"
        )
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(logging.Formatter(_FORMAT))
        root.addHandler(file_handler)
    except OSError as exc:
        root.warning("Could not create log file in %s: %s", log_dir, exc)

    for name in _NOISY:
        logging.getLogger(name).setLevel(logging.WARNING)
    # Engine records go to transcribe.log and propagate to the handlers above (no duplicate console).
    setup_engine_logging(log_dir=log_dir, console=False)
