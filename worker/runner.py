"""Process entry point for the local inference agent."""
from __future__ import annotations

import logging
from threading import Event, Thread
from uuid import uuid4

from pydantic import ValidationError

from integrations.api.client import LocalAgentAPIClient
from worker.bootstrap import build_agent
from worker.config import ConfigurationError, Settings, load_private_environment
from worker.logging_setup import configure_logging

logger = logging.getLogger(__name__)


def main() -> None:
    try:
        load_private_environment()
        settings = Settings()
        configure_logging(settings.log_dir, settings.log_level)
        api_url, token = settings.require_api()
        api = LocalAgentAPIClient(api_url, token)
        agent = build_agent(settings, api_client=api)
    except (ConfigurationError, ValidationError) as exc:
        raise SystemExit(f"Configuration error: {exc}") from exc

    worker_id = f"local-agent-{uuid4()}"
    stop_heartbeat = Event()

    def publish_status() -> None:
        while not stop_heartbeat.wait(settings.worker_status_heartbeat_seconds):
            try:
                api.set_status(worker_id, "online")
            except Exception:
                logger.exception("Unable to publish Local Agent heartbeat")

    try:
        api.set_status(worker_id, "online")
        heartbeat = Thread(target=publish_status, name="local-agent-status", daemon=True)
        heartbeat.start()
        logger.info("Local inference agent started; API owns queue state and persistence.")
        agent.run_forever()
    except KeyboardInterrupt:
        logger.info("Stopping on user request.")
    finally:
        stop_heartbeat.set()
        if "heartbeat" in locals():
            heartbeat.join(timeout=settings.worker_status_heartbeat_seconds + 1)
        try:
            api.set_status(worker_id, "offline")
        except Exception:
            logger.exception("Unable to publish Local Agent shutdown status")
        api.close()


if __name__ == "__main__":
    main()
