#!/usr/bin/env python3
"""
Run a HITL interactive evaluation session.

Main entry point for launching headed (GUI) or headless (server) HITL
experiments.  Loads the application config, creates the state machine,
and runs the simulation loop.

Usage:
    python scripts/run_hitl.py --config config/rearrange_example.yaml
    python scripts/run_hitl.py --config config/rearrange_example.yaml \
        --override habitat_hitl.experimental.headless.do_headless=true
    python scripts/run_hitl.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Ensure the project root is on sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.app_states.state_machine import StateMachine
from src.core.config_loader import load_hitl_config
from src.core.hitl_main import hitl_main

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def create_app_state(app_service):
    """Factory that creates the default state machine."""
    return StateMachine(app_service)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to the application YAML config file.",
    )
    parser.add_argument(
        "--override",
        type=str,
        nargs="*",
        default=[],
        help=(
            "Dotlist config overrides. "
            "Example: habitat_hitl.window.width=1920 "
            "habitat_hitl.target_sps=60"
        ),
    )
    args = parser.parse_args()

    logger.info("Loading config from: %s", args.config)
    config = load_hitl_config(args.config, overrides=args.override)

    logger.info("Starting HITL session...")
    summary = hitl_main(config, create_app_state_fn=create_app_state)

    logger.info("Session summary: %s", summary)


if __name__ == "__main__":
    main()
