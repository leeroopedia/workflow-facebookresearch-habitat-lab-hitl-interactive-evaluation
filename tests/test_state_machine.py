"""Tests for the state machine."""

import sys
from pathlib import Path

import pytest
from omegaconf import OmegaConf

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.app_states.app_service import AppService
from src.app_states.state_machine import Phase, StateMachine
from src.recording.step_recorder import NullRecorder


def _make_service() -> AppService:
    config = OmegaConf.create(
        {
            "habitat_hitl": {
                "window": {"width": 800, "height": 600},
                "target_sps": 10,
            },
            "app": {
                "session": {
                    "max_episode_steps": 5,
                    "task_percent_complete_threshold": 0.95,
                },
            },
        }
    )
    return AppService(
        config=config,
        hitl_config=config.habitat_hitl,
        step_recorder=NullRecorder(),
    )


class TestStateMachine:
    def test_starts_in_lobby(self) -> None:
        sm = StateMachine(_make_service())
        assert sm._current_phase == Phase.LOBBY

    def test_lobby_transitions_to_load_episode(self) -> None:
        sm = StateMachine(_make_service())
        sm.sim_update(dt=0.1, post_sim_update_dict={})
        # After one update the lobby auto-advances
        assert sm._current_phase == Phase.LOAD_EPISODE

    def test_full_lifecycle(self) -> None:
        sm = StateMachine(_make_service())
        # Advance through all phases
        for _ in range(100):
            sm.sim_update(dt=0.1, post_sim_update_dict={})
            if sm._current_phase == Phase.END_SESSION:
                break
        assert sm._current_phase == Phase.END_SESSION
