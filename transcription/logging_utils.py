"""Logging for the standalone engine: `transcribe` logger -> console + transcribe.log."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

DEFAULT_LOG_DIR = Path("logs")
DEFAULT_LOG_FILE = "transcribe.log"
_FILE_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s:%(lineno)d | %(message)s"


def setup_logging(
    verbose: bool = False,
    log_dir: Path = DEFAULT_LOG_DIR,
    console: bool = True,
) -> logging.Logger:
    """Configure and return the `transcribe` logger (idempotent).

    The file always captures DEBUG. `console=False` is for hosts (the worker) that already own
    the console through the root logger; records still propagate to it.
    """
    logger = logging.getLogger("transcribe")
    logger.setLevel(logging.DEBUG)
    if logger.handlers:
        return logger

    if console:
        handler = logging.StreamHandler(stream=sys.stdout)
        handler.setLevel(logging.DEBUG if verbose else logging.INFO)
        fmt = _FILE_FORMAT if verbose else "%(asctime)s | %(levelname)-8s | %(message)s"
        handler.setFormatter(logging.Formatter(fmt, datefmt="%H:%M:%S"))
        logger.addHandler(handler)

    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_dir / DEFAULT_LOG_FILE, encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(logging.Formatter(_FILE_FORMAT))
        logger.addHandler(file_handler)
    except OSError as exc:  # file logging is best-effort
        logger.warning("Could not create log file in %s: %s", log_dir, exc)

    third_party_level = logging.DEBUG if verbose else logging.WARNING
    for name in ("faster_whisper", "ctranslate2", "urllib3", "huggingface_hub"):
        logging.getLogger(name).setLevel(third_party_level)
    return logger
