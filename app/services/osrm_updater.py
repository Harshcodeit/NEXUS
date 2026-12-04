import json
import logging
import os
import shlex
import subprocess


logger = logging.getLogger(__name__)


def process_risk_updates(updates: list[dict[str, str | float | None]]) -> None:
    command = os.getenv("OSRM_RISK_UPDATE_COMMAND")
    if not updates:
        return
    if not command:
        logger.warning("Risk changes detected but OSRM_RISK_UPDATE_COMMAND is not configured")
        return

    try:
        subprocess.run(
            shlex.split(command),
            input=json.dumps({"updates": updates}),
            text=True,
            capture_output=True,
            check=True,
            timeout=float(os.getenv("OSRM_RISK_UPDATE_TIMEOUT_S", "60")),
        )
    except (OSError, subprocess.SubprocessError, ValueError):
        logger.exception("OSRM risk update command failed")