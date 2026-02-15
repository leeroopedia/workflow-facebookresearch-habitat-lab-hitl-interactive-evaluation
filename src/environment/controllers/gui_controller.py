"""
GUI controllers that translate human input into Habitat actions.

Two flavours mirror the reference implementation:

* :class:`GuiRobotController` — drives a wheeled robot (e.g. Spot)
  using keyboard velocity commands.
* :class:`GuiHumanoidController` — drives an articulated humanoid avatar
  with walk / pick / place / throw capabilities.

Both inherit from :class:`GuiController`, the abstract base that
defines the interface used by the driver.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


class GuiController(ABC):
    """Abstract base for human-input controllers.

    Args:
        agent_index: Index of the agent this controller drives.
        lin_speed: Linear movement speed multiplier.
        ang_speed: Angular (turning) speed multiplier.
    """

    def __init__(
        self,
        agent_index: int,
        lin_speed: float = 10.0,
        ang_speed: float = 10.0,
    ) -> None:
        self._agent_index = agent_index
        self._lin_speed = lin_speed
        self._ang_speed = ang_speed

    @property
    def agent_index(self) -> int:
        return self._agent_index

    @abstractmethod
    def act(self, observations: Dict[str, Any]) -> np.ndarray:
        """Compute an action from the current input state.

        Args:
            observations: Current environment observations (may be
                empty if the controller relies only on GUI input).

        Returns:
            Action array compatible with the agent's action space.
        """

    def on_environment_reset(self) -> None:
        """Called when the episode resets."""

    def set_act_hints(
        self,
        walk_dir: Optional[np.ndarray] = None,
        distance: Optional[float] = None,
        grasp_object_id: Optional[int] = None,
        drop_position: Optional[np.ndarray] = None,
        throw_velocity: Optional[np.ndarray] = None,
    ) -> None:
        """Receive high-level hints from the app state.

        These hints allow the app state to influence the controller's
        behaviour (e.g. click-to-navigate sets *walk_dir* and
        *distance*).
        """


# ---------------------------------------------------------------------------
# Robot controller
# ---------------------------------------------------------------------------


class GuiRobotController(GuiController):
    """Controller for a wheeled/legged robot (e.g. Spot).

    Translates keyboard-style forward/backward and turn commands into
    a velocity action vector ``[linear_vel, angular_vel]``.
    """

    def __init__(
        self,
        agent_index: int,
        lin_speed: float = 10.0,
        ang_speed: float = 10.0,
    ) -> None:
        super().__init__(agent_index, lin_speed, ang_speed)
        self._forward: float = 0.0
        self._turn: float = 0.0

    def act(self, observations: Dict[str, Any]) -> np.ndarray:
        """Return ``[linear_velocity, angular_velocity]``."""
        linear_vel = self._forward * self._lin_speed
        angular_vel = self._turn * self._ang_speed
        return np.array([linear_vel, angular_vel], dtype=np.float32)

    def on_environment_reset(self) -> None:
        self._forward = 0.0
        self._turn = 0.0

    def set_act_hints(
        self,
        walk_dir: Optional[np.ndarray] = None,
        distance: Optional[float] = None,
        **kwargs: Any,
    ) -> None:
        if walk_dir is not None:
            self._forward = float(np.clip(walk_dir[0], -1.0, 1.0))
            if len(walk_dir) > 1:
                self._turn = float(np.clip(walk_dir[1], -1.0, 1.0))


# ---------------------------------------------------------------------------
# Humanoid controller
# ---------------------------------------------------------------------------


class GuiHumanoidController(GuiController):
    """Controller for an articulated humanoid avatar.

    Supports walk, pick, place, and throw actions driven by the
    :meth:`set_act_hints` interface.
    """

    def __init__(
        self,
        agent_index: int,
        lin_speed: float = 10.0,
        ang_speed: float = 10.0,
    ) -> None:
        super().__init__(agent_index, lin_speed, ang_speed)

        # Movement state
        self._walk_dir: Optional[np.ndarray] = None
        self._walk_distance: Optional[float] = None

        # Interaction hints
        self._grasp_obj_id: Optional[int] = None
        self._drop_pos: Optional[np.ndarray] = None
        self._throw_vel: Optional[np.ndarray] = None

        # Grasped object tracking
        self._is_grasping: bool = False

    def act(self, observations: Dict[str, Any]) -> np.ndarray:
        """Produce a humanoid action array.

        The action encodes movement direction and optional interaction
        flags.  The exact layout depends on the Habitat humanoid action
        space; here we use a simplified 6-D representation:

        ``[dx, dy, dz, grasp_flag, drop_flag, throw_flag]``
        """
        action = np.zeros(6, dtype=np.float32)

        # Walking
        if self._walk_dir is not None:
            speed = self._lin_speed
            if self._walk_distance is not None:
                speed = min(speed, self._walk_distance)
            action[0] = self._walk_dir[0] * speed
            if len(self._walk_dir) > 1:
                action[1] = self._walk_dir[1] * speed
            if len(self._walk_dir) > 2:
                action[2] = self._walk_dir[2] * speed

        # Grasp
        if self._grasp_obj_id is not None and not self._is_grasping:
            action[3] = 1.0
            self._is_grasping = True
            logger.debug("Humanoid agent %d: grasping object %d", self._agent_index, self._grasp_obj_id)

        # Drop / place
        if self._drop_pos is not None and self._is_grasping:
            action[4] = 1.0
            self._is_grasping = False
            logger.debug("Humanoid agent %d: placing object", self._agent_index)

        # Throw
        if self._throw_vel is not None and self._is_grasping:
            action[5] = 1.0
            self._is_grasping = False
            logger.debug("Humanoid agent %d: throwing object", self._agent_index)

        # Clear one-shot hints
        self._grasp_obj_id = None
        self._drop_pos = None
        self._throw_vel = None

        return action

    def on_environment_reset(self) -> None:
        self._walk_dir = None
        self._walk_distance = None
        self._grasp_obj_id = None
        self._drop_pos = None
        self._throw_vel = None
        self._is_grasping = False

    def set_act_hints(
        self,
        walk_dir: Optional[np.ndarray] = None,
        distance: Optional[float] = None,
        grasp_object_id: Optional[int] = None,
        drop_position: Optional[np.ndarray] = None,
        throw_velocity: Optional[np.ndarray] = None,
    ) -> None:
        self._walk_dir = walk_dir
        self._walk_distance = distance
        self._grasp_obj_id = grasp_object_id
        self._drop_pos = drop_position
        self._throw_vel = throw_velocity
