"""
State machine for multi-phase HITL experiments.

Implements the state-machine pattern used by ``rearrange_v2`` where
an experiment progresses through multiple phases:

    Lobby -> LoadEpisode -> Play -> Feedback -> EndSession

Each phase is a lightweight :class:`AppStateBase` subclass.  The
:class:`StateMachine` drives transitions by querying the current
state's :meth:`get_next_state` method every frame.
"""

from __future__ import annotations

import logging
import time
from enum import Enum, auto
from typing import Any, Callable, Dict, List, Optional

from src.app_states.app_service import AppService
from src.app_states.app_state_abc import AppState

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Phases
# ---------------------------------------------------------------------------

class Phase(Enum):
    """Built-in experiment phases."""

    LOBBY = auto()
    LOAD_EPISODE = auto()
    PLAY = auto()
    FEEDBACK = auto()
    END_SESSION = auto()


# ---------------------------------------------------------------------------
# Individual phase states
# ---------------------------------------------------------------------------

class AppStateBase:
    """Lightweight base for individual phase states.

    Subclasses override :meth:`sim_update`, :meth:`on_enter`, and
    :meth:`get_next_state` as needed.

    Args:
        app_service: Shared service container.
        phase: The phase this state represents.
    """

    def __init__(self, app_service: AppService, phase: Phase) -> None:
        self.app_service = app_service
        self.phase = phase

    def on_enter(self) -> None:
        """Called once when this state becomes active."""
        logger.info("Entering phase: %s", self.phase.name)

    def sim_update(self, dt: float, post_sim_update_dict: Dict[str, Any]) -> None:
        """Per-frame logic for this phase."""

    def on_environment_reset(self, episode_recorder_dict: Dict[str, Any]) -> None:
        """Called when the episode resets."""

    def record_state(self) -> None:
        """Record app-specific data for this phase."""

    def get_next_state(self) -> Optional[Phase]:
        """Return the next phase to transition to, or ``None`` to stay."""
        return None


class LobbyState(AppStateBase):
    """Wait for remote participants to connect before proceeding."""

    def __init__(self, app_service: AppService) -> None:
        super().__init__(app_service, Phase.LOBBY)
        self._ready = False

    def sim_update(self, dt: float, post_sim_update_dict: Dict[str, Any]) -> None:
        # In a real implementation this checks remote client connections.
        # Here we auto-advance for demonstration purposes.
        self._ready = True

    def get_next_state(self) -> Optional[Phase]:
        return Phase.LOAD_EPISODE if self._ready else None


class LoadEpisodeState(AppStateBase):
    """Trigger an environment reset to load the next episode."""

    def __init__(self, app_service: AppService) -> None:
        super().__init__(app_service, Phase.LOAD_EPISODE)
        self._loaded = False

    def on_enter(self) -> None:
        super().on_enter()
        self._loaded = False

    def sim_update(self, dt: float, post_sim_update_dict: Dict[str, Any]) -> None:
        # Episode loading happens on the driver side; signal readiness.
        self._loaded = True

    def get_next_state(self) -> Optional[Phase]:
        return Phase.PLAY if self._loaded else None


class PlayState(AppStateBase):
    """Main interactive gameplay / evaluation phase.

    Runs until the task is complete or the step limit is reached.
    """

    def __init__(self, app_service: AppService) -> None:
        super().__init__(app_service, Phase.PLAY)
        self._steps = 0
        self._max_steps: int = (
            app_service.config
            .get("app", {})
            .get("session", {})
            .get("max_episode_steps", 1500)
        )
        self._completion_threshold: float = (
            app_service.config
            .get("app", {})
            .get("session", {})
            .get("task_percent_complete_threshold", 0.95)
        )

    def on_enter(self) -> None:
        super().on_enter()
        self._steps = 0

    def sim_update(self, dt: float, post_sim_update_dict: Dict[str, Any]) -> None:
        self._steps += 1

    def record_state(self) -> None:
        self.app_service.step_recorder.record("play_step", self._steps)

    def get_next_state(self) -> Optional[Phase]:
        metrics = self.app_service.get_metrics()
        task_complete = metrics.get("task_percent_complete", 0.0)

        if task_complete >= self._completion_threshold:
            logger.info("Task complete (%.1f%%).", task_complete * 100)
            return Phase.FEEDBACK
        if self._steps >= self._max_steps:
            logger.info("Step limit reached (%d).", self._max_steps)
            return Phase.FEEDBACK
        return None


class FeedbackState(AppStateBase):
    """Collect participant feedback (rating, comments)."""

    def __init__(self, app_service: AppService) -> None:
        super().__init__(app_service, Phase.FEEDBACK)
        self._done = False

    def on_enter(self) -> None:
        super().on_enter()
        self._done = False

    def sim_update(self, dt: float, post_sim_update_dict: Dict[str, Any]) -> None:
        # In a real implementation this displays a feedback UI and waits
        # for user input.  Auto-advance for demonstration.
        self._done = True

    def get_next_state(self) -> Optional[Phase]:
        return Phase.END_SESSION if self._done else None


class EndSessionState(AppStateBase):
    """Finalise and save session data."""

    def __init__(self, app_service: AppService) -> None:
        super().__init__(app_service, Phase.END_SESSION)

    def on_enter(self) -> None:
        super().on_enter()
        self.app_service.end_episode()


# ---------------------------------------------------------------------------
# State Machine
# ---------------------------------------------------------------------------

_DEFAULT_PHASE_MAP = {
    Phase.LOBBY: LobbyState,
    Phase.LOAD_EPISODE: LoadEpisodeState,
    Phase.PLAY: PlayState,
    Phase.FEEDBACK: FeedbackState,
    Phase.END_SESSION: EndSessionState,
}


class StateMachine(AppState):
    """Top-level state machine that the driver treats as a single AppState.

    Manages transitions between :class:`AppStateBase` sub-states.

    Args:
        app_service: Shared service container.
        phase_map: Optional mapping from :class:`Phase` to state class.
            Defaults to the built-in phases.
        initial_phase: Phase to start in.  Defaults to
            :attr:`Phase.LOBBY`.
    """

    def __init__(
        self,
        app_service: AppService,
        phase_map: Optional[Dict[Phase, type]] = None,
        initial_phase: Phase = Phase.LOBBY,
    ) -> None:
        self._app_service = app_service
        self._phase_map = phase_map or _DEFAULT_PHASE_MAP
        self._current_phase = initial_phase
        self._current_state = self._make_state(initial_phase)
        self._current_state.on_enter()

    # -- AppState interface -------------------------------------------------

    def sim_update(self, dt: float, post_sim_update_dict: Dict[str, Any]) -> None:
        self._current_state.sim_update(dt, post_sim_update_dict)
        next_phase = self._current_state.get_next_state()
        if next_phase is not None and next_phase != self._current_phase:
            self._transition_to(next_phase)

    def on_environment_reset(self, episode_recorder_dict: Dict[str, Any]) -> None:
        self._current_state.on_environment_reset(episode_recorder_dict)

    def record_state(self) -> None:
        self._current_state.record_state()

    # -- Internals ----------------------------------------------------------

    def _make_state(self, phase: Phase) -> AppStateBase:
        cls = self._phase_map.get(phase)
        if cls is None:
            raise ValueError(f"No state class registered for phase {phase}")
        return cls(self._app_service)

    def _transition_to(self, phase: Phase) -> None:
        logger.info(
            "State transition: %s -> %s",
            self._current_phase.name,
            phase.name,
        )
        self._current_phase = phase
        self._current_state = self._make_state(phase)
        self._current_state.on_enter()
