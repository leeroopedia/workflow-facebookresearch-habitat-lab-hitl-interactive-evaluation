"""
Dependency-injection container for HITL application states.

:class:`AppService` aggregates all framework services (environment,
controllers, recorder, config) behind read-only properties so that
``AppState`` implementations stay decoupled from driver internals.
This mirrors the pattern in
``habitat-hitl/habitat_hitl/app_states/app_service.py``.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional

from omegaconf import DictConfig

from src.recording.step_recorder import BaseRecorder, NullRecorder

logger = logging.getLogger(__name__)


class AppService:
    """Read-only container of framework services injected into app states.

    Args:
        config: Full application config.
        hitl_config: The ``habitat_hitl`` sub-config.
        step_recorder: Active step recorder.
        gui_agent_controllers: GUI (human) controllers.
        all_agent_controllers: All controllers (GUI + policy).
        end_episode: Callback to end the current episode.
        get_metrics: Callback returning current task metrics.
    """

    def __init__(
        self,
        *,
        config: DictConfig,
        hitl_config: DictConfig,
        step_recorder: Optional[BaseRecorder] = None,
        gui_agent_controllers: Optional[List[Any]] = None,
        all_agent_controllers: Optional[List[Any]] = None,
        end_episode: Optional[Callable[[], None]] = None,
        get_metrics: Optional[Callable[[], Dict[str, float]]] = None,
    ) -> None:
        self._config = config
        self._hitl_config = hitl_config
        self._step_recorder = step_recorder or NullRecorder()
        self._gui_agent_controllers = gui_agent_controllers or []
        self._all_agent_controllers = all_agent_controllers or []
        self._end_episode = end_episode or (lambda: None)
        self._get_metrics = get_metrics or (lambda: {})

    # -- Read-only accessors -----------------------------------------------

    @property
    def config(self) -> DictConfig:
        """Full application config."""
        return self._config

    @property
    def hitl_config(self) -> DictConfig:
        """The ``habitat_hitl`` section of the config."""
        return self._hitl_config

    @property
    def step_recorder(self) -> BaseRecorder:
        """Active step recorder for per-step data collection."""
        return self._step_recorder

    @property
    def gui_agent_controllers(self) -> List[Any]:
        """Human-controlled (GUI) agent controllers."""
        return self._gui_agent_controllers

    @property
    def all_agent_controllers(self) -> List[Any]:
        """All agent controllers (GUI + policy)."""
        return self._all_agent_controllers

    def end_episode(self) -> None:
        """Signal the driver to end the current episode."""
        self._end_episode()

    def get_metrics(self) -> Dict[str, float]:
        """Return current task metrics from the environment."""
        return self._get_metrics()
