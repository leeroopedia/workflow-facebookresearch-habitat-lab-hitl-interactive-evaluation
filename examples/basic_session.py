#!/usr/bin/env python3
"""
Minimal example: run a HITL session with default settings.

Demonstrates the simplest usage of the framework — load a config and
run a session with the built-in state machine.

Usage:
    python examples/basic_session.py
"""

import logging
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from omegaconf import OmegaConf

from src.app_states.state_machine import StateMachine
from src.core.hitl_main import hitl_main

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)


def main() -> None:
    # Build a minimal config programmatically (no YAML file needed)
    config = OmegaConf.create(
        {
            "habitat_hitl": {
                "window": {"width": 800, "height": 600, "title": "Basic HITL Example"},
                "target_sps": 10,
                "gui_controlled_agents": [],
                "networking": {"enable": False},
                "data_collection": {"save_episode_record": False},
                "experimental": {
                    "headless": {
                        "do_headless": True,
                        "exit_after": 3,
                        "target_fps": 10,
                    }
                },
            },
            "app": {
                "session": {
                    "max_episodes": 2,
                    "max_episode_steps": 50,
                },
            },
        }
    )

    summary = hitl_main(
        config,
        create_app_state_fn=lambda svc: StateMachine(svc),
    )
    print(f"Session complete: {summary}")


if __name__ == "__main__":
    main()
