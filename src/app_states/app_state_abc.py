"""
Abstract base class for HITL application states.

Every HITL application implements one or more :class:`AppState`
subclasses.  The driver calls the three required hooks at the
appropriate points in the episode lifecycle:

* :meth:`sim_update` — once per frame.
* :meth:`on_environment_reset` — when a new episode begins.
* :meth:`record_state` — after each environment step (for data
  collection).

More complex applications compose multiple ``AppState`` subclasses
inside a state machine (see :mod:`src.app_states.state_machine`).
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict

logger = logging.getLogger(__name__)


class AppState(ABC):
    """Minimal interface that every HITL application state must satisfy."""

    @abstractmethod
    def sim_update(self, dt: float, post_sim_update_dict: Dict[str, Any]) -> None:
        """Called every frame by the driver.

        The state should execute its per-frame logic (UI updates, agent
        hints, camera management) and populate *post_sim_update_dict*
        with any data the driver needs (e.g. ``cam_transform``).

        Args:
            dt: Wall-clock seconds since the previous frame.
            post_sim_update_dict: Mutable dict the state writes into.
        """

    @abstractmethod
    def on_environment_reset(self, episode_recorder_dict: Dict[str, Any]) -> None:
        """Called when the environment resets for a new episode.

        Args:
            episode_recorder_dict: Mutable dict for recording per-episode
                metadata (episode index, scene id, etc.).
        """

    @abstractmethod
    def record_state(self) -> None:
        """Called after each environment step to record app-specific data.

        Implementations should write to the step recorder available
        through the :class:`~src.app_states.app_service.AppService`.
        """


class DefaultAppState(AppState):
    """Pass-through state that does nothing.

    Used when no application state factory is provided to
    :func:`~src.core.hitl_main.hitl_main`.
    """

    def sim_update(self, dt: float, post_sim_update_dict: Dict[str, Any]) -> None:
        pass

    def on_environment_reset(self, episode_recorder_dict: Dict[str, Any]) -> None:
        logger.debug("DefaultAppState: environment reset.")

    def record_state(self) -> None:
        pass
