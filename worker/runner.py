"""Process entry point for the local agent."""

from __future__ import annotations

import logging

from pydantic import ValidationError

from worker.bootstrap import build_agent
from worker.config import ConfigurationError, Settings, load_private_environment
from worker.logging_setup import configure_logging

logger = logging.getLogger(__name__)


def main() -> None:
    try:
        load_private_environment()
        settings = Settings()
        configure_logging(settings.log_dir, settings.log_level)
        agent = build_agent(settings)
    except (ConfigurationError, ValidationError) as exc:
        raise SystemExit(f"Configuration error: {exc}") from exc
    try:
        agent.run_forever()
    except KeyboardInterrupt:
        logger.info("Stopping on user request.")


if __name__ == "__main__":
    main()
