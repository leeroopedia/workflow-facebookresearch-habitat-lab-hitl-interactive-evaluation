"""Tests for GUI and baselines controllers."""

import sys
from pathlib import Path

import numpy as np
import pytest

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.environment.controllers.gui_controller import (
    GuiHumanoidController,
    GuiRobotController,
)
from src.environment.controllers.baselines_controller import BaselinesController


class TestGuiRobotController:
    def test_default_action_is_zero(self) -> None:
        ctrl = GuiRobotController(agent_index=0)
        action = ctrl.act(observations={})
        np.testing.assert_array_equal(action, [0.0, 0.0])

    def test_set_walk_dir(self) -> None:
        ctrl = GuiRobotController(agent_index=0, lin_speed=5.0, ang_speed=3.0)
        ctrl.set_act_hints(walk_dir=np.array([1.0, -0.5]))
        action = ctrl.act(observations={})
        assert action[0] == pytest.approx(5.0)
        assert action[1] == pytest.approx(-1.5)

    def test_reset_clears_state(self) -> None:
        ctrl = GuiRobotController(agent_index=1)
        ctrl.set_act_hints(walk_dir=np.array([1.0, 1.0]))
        ctrl.on_environment_reset()
        action = ctrl.act(observations={})
        np.testing.assert_array_equal(action, [0.0, 0.0])


class TestGuiHumanoidController:
    def test_default_action_is_zero(self) -> None:
        ctrl = GuiHumanoidController(agent_index=0)
        action = ctrl.act(observations={})
        assert action.shape == (6,)
        np.testing.assert_array_equal(action, np.zeros(6))

    def test_grasp_flag(self) -> None:
        ctrl = GuiHumanoidController(agent_index=0)
        ctrl.set_act_hints(grasp_object_id=42)
        action = ctrl.act(observations={})
        assert action[3] == 1.0  # grasp flag set
        assert ctrl._is_grasping is True


class TestBaselinesController:
    def test_no_checkpoint_returns_zero(self) -> None:
        ctrl = BaselinesController(agent_index=0)
        action = ctrl.act(observations={})
        np.testing.assert_array_equal(action, [0.0, 0.0])

    def test_agent_index(self) -> None:
        ctrl = BaselinesController(agent_index=3)
        assert ctrl.agent_index == 3
