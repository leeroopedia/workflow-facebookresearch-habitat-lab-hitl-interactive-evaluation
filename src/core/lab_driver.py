"""
Primary HITL driver that manages the Habitat environment lifecycle.

The :class:`LabDriver` owns the simulation environment, the set of
agent controllers (both human-controlled and policy-controlled), and
the current :class:`~src.app_states.app_state_abc.AppState`.  Each
frame it:

1. Delegates app-specific logic to the current ``AppState``.
2. Collects actions from every controller (GUI and baseline).
3. Steps the Habitat environment.
4. Records episode data when data-collection is enabled.

This mirrors ``habitat-hitl/_internal/lab_driver.py`` from the
reference implementation.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable, Dict, List, Optional

import numpy as np
from omegaconf import DictConfig, OmegaConf

from src.app_states.app_service import AppService
from src.app_states.app_state_abc import AppState, DefaultAppState
from src.environment.controllers.baselines_controller import BaselinesController
from src.environment.controllers.gui_controller import (
    GuiController,
    GuiHumanoidController,
    GuiRobotController,
)
from src.recording.step_recorder import NullRecorder, StepRecorder

logger = logging.getLogger(__name__)


class LabDriver:
    """Main simulation driver for HITL interactive experiments.

    Manages environment creation, controller wiring, the frame-level
    simulation loop, and episode lifecycle (reset / step / end).

    Args:
        config: Full application config.
        hitl_config: The ``habitat_hitl`` sub-config.
        create_app_state_fn: Factory for the application's
            :class:`AppState`.  Receives an :class:`AppService` and
            returns the initial state.
    """

    def __init__(
        self,
        config: DictConfig,
        hitl_config: DictConfig,
        create_app_state_fn: Optional[Callable[[AppService], AppState]] = None,
    ) -> None:
        self._config = config
        self._hitl_config = hitl_config
        self._should_exit = False
        self._episodes_completed = 0
        self._current_episode: int = 0

        # Data collection
        data_cfg = hitl_config.get("data_collection", {})
        if data_cfg.get("save_episode_record", False):
            self._step_recorder = StepRecorder()
            logger.info("Data collection ENABLED.")
        else:
            self._step_recorder = NullRecorder()

        # Build controllers
        self._gui_controllers: List[GuiController] = []
        self._policy_controllers: List[BaselinesController] = []
        self._all_controllers: list = []
        self._setup_controllers(config, hitl_config)

        # Episode recording metadata
        self._episode_recorder_dict: Dict[str, Any] = {}

        # Build the AppService container
        self._app_service = AppService(
            config=config,
            hitl_config=hitl_config,
            step_recorder=self._step_recorder,
            gui_agent_controllers=self._gui_controllers,
            all_agent_controllers=self._all_controllers,
            end_episode=self._end_episode,
            get_metrics=self._get_metrics,
        )

        # Instantiate the application state
        if create_app_state_fn is not None:
            self._app_state: AppState = create_app_state_fn(self._app_service)
        else:
            self._app_state = DefaultAppState()

        # Trigger initial episode reset
        self._reset_environment()
        logger.info("LabDriver initialised with %d controller(s).", len(self._all_controllers))

    # ------------------------------------------------------------------
    # Public properties
    # ------------------------------------------------------------------

    @property
    def should_exit(self) -> bool:
        """Whether the driver has signalled that the session should end."""
        return self._should_exit

    @property
    def episodes_completed(self) -> int:
        """Number of episodes completed so far."""
        return self._episodes_completed

    # ------------------------------------------------------------------
    # Frame loop
    # ------------------------------------------------------------------

    def sim_update(self, dt: float) -> Dict[str, Any]:
        """Execute one simulation frame.

        Called by :func:`hitl_main` each tick.

        Args:
            dt: Wall-clock delta time since the last frame (seconds).

        Returns:
            Post-sim update dict populated by the AppState (may contain
            ``cam_transform``, ``debug_images``, etc.).
        """
        post_sim_update_dict: Dict[str, Any] = {}

        # 1. Delegate to app state
        self._app_state.sim_update(dt, post_sim_update_dict)

        # 2. Collect actions from all controllers
        actions = self._compute_actions()

        # 3. Step the environment (simulated here)
        observations, reward, done, info = self._env_step(actions)

        # 4. Record step data
        self._record_step(actions, observations, reward, done, info)
        self._app_state.record_state()

        # 5. Handle episode end
        if done:
            self._end_episode()
            max_episodes = self._config.get("app", {}).get("session", {}).get("max_episodes", None)
            if max_episodes is not None and self._episodes_completed >= max_episodes:
                logger.info("Reached max episodes (%d). Ending session.", max_episodes)
                self._should_exit = True
            else:
                self._reset_environment()

        return post_sim_update_dict

    def close(self) -> None:
        """Clean up resources."""
        logger.info("Closing LabDriver. Episodes completed: %d", self._episodes_completed)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _setup_controllers(
        self, config: DictConfig, hitl_config: DictConfig
    ) -> None:
        """Instantiate GUI and policy controllers from config."""
        gui_agent_defs = hitl_config.get("gui_controlled_agents", [])
        app_agents = config.get("app", {}).get("agents", {})

        for agent_def in gui_agent_defs:
            agent_idx = agent_def.get("agent_index", 0)
            agent_app_cfg = app_agents.get(agent_idx, {})
            controller_type = agent_app_cfg.get("controller_type", "robot")

            if controller_type == "humanoid":
                ctrl = GuiHumanoidController(
                    agent_index=agent_idx,
                    lin_speed=agent_def.get("lin_speed", 10.0),
                    ang_speed=agent_def.get("ang_speed", 10.0),
                )
            else:
                ctrl = GuiRobotController(
                    agent_index=agent_idx,
                    lin_speed=agent_def.get("lin_speed", 10.0),
                    ang_speed=agent_def.get("ang_speed", 10.0),
                )

            self._gui_controllers.append(ctrl)
            self._all_controllers.append(ctrl)
            logger.info(
                "Created %s controller for agent %d",
                controller_type,
                agent_idx,
            )

        # Policy-controlled agents
        for agent_idx, agent_cfg in (app_agents or {}).items():
            if not isinstance(agent_idx, int):
                try:
                    agent_idx = int(agent_idx)
                except (ValueError, TypeError):
                    continue
            if agent_cfg.get("is_policy_controlled", False):
                checkpoint = agent_cfg.get("checkpoint_path", "")
                ctrl = BaselinesController(
                    agent_index=agent_idx,
                    checkpoint_path=checkpoint,
                )
                self._policy_controllers.append(ctrl)
                self._all_controllers.append(ctrl)
                logger.info(
                    "Created baselines controller for agent %d (ckpt: %s)",
                    agent_idx,
                    checkpoint,
                )

    def _compute_actions(self) -> Dict[int, np.ndarray]:
        """Gather actions from all controllers.

        Returns:
            Mapping from agent index to action array.
        """
        actions: Dict[int, np.ndarray] = {}
        for ctrl in self._all_controllers:
            action = ctrl.act(observations={})
            actions[ctrl.agent_index] = action
        return actions

    def _env_step(
        self, actions: Dict[int, np.ndarray]
    ) -> tuple:
        """Step the Habitat environment.

        In a full integration this calls ``habitat.Env.step()``.
        Here we provide a placeholder that demonstrates the interface.

        Returns:
            Tuple of (observations, reward, done, info).
        """
        # Placeholder: in production this wraps the actual Habitat env
        observations: Dict[str, Any] = {}
        reward: float = 0.0
        done: bool = False
        info: Dict[str, Any] = {"task_percent_complete": 0.0}
        return observations, reward, done, info

    def _record_step(
        self,
        actions: Dict[int, np.ndarray],
        observations: Dict[str, Any],
        reward: float,
        done: bool,
        info: Dict[str, Any],
    ) -> None:
        """Record a single step to the step recorder."""
        self._step_recorder.record("actions", {str(k): v.tolist() if hasattr(v, "tolist") else v for k, v in actions.items()})
        self._step_recorder.record("reward", reward)
        self._step_recorder.record("done", done)
        self._step_recorder.record("info", info)
        self._step_recorder.finish_step()

    def _reset_environment(self) -> None:
        """Reset the environment for a new episode."""
        self._current_episode += 1
        self._episode_recorder_dict = {
            "episode_index": self._current_episode,
            "start_timestamp": time.time(),
        }

        for ctrl in self._all_controllers:
            ctrl.on_environment_reset()

        self._step_recorder.reset()
        self._app_state.on_environment_reset(self._episode_recorder_dict)

        logger.info("Environment reset for episode %d.", self._current_episode)

    def _end_episode(self) -> None:
        """Finalise the current episode."""
        self._episode_recorder_dict["end_timestamp"] = time.time()
        self._episodes_completed += 1
        logger.info(
            "Episode %d ended. Total completed: %d",
            self._current_episode,
            self._episodes_completed,
        )

    def _get_metrics(self) -> Dict[str, float]:
        """Return current task metrics (placeholder)."""
        return {"task_percent_complete": 0.0, "success": 0.0}
