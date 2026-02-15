"""
AI policy controller wrapping a pre-trained RL checkpoint.

:class:`BaselinesController` loads a habitat-baselines checkpoint and
runs inference each frame to produce actions.  In the reference
implementation this wraps the full ``AgentAccessMgr`` pipeline including
observation transforms, RNN hidden-state management, and action
post-processing.

This standalone version demonstrates the interface and data flow
without requiring the full ``habitat-baselines`` dependency.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


class BaselinesController:
    """Controller that generates actions from a trained RL policy.

    Args:
        agent_index: Index of the agent this controller drives.
        checkpoint_path: Path to a ``.pth`` checkpoint file.  May be
            empty/missing for demonstration purposes.
        device: Torch device string (e.g. ``"cuda:0"`` or ``"cpu"``).
    """

    def __init__(
        self,
        agent_index: int,
        checkpoint_path: str = "",
        device: str = "cpu",
    ) -> None:
        self._agent_index = agent_index
        self._checkpoint_path = checkpoint_path
        self._device = device

        # RNN hidden state (managed across steps, reset on new episode)
        self._hidden_state: Optional[np.ndarray] = None
        self._prev_action: Optional[np.ndarray] = None
        self._not_done_mask: float = 0.0

        # Attempt to load the policy
        self._policy_loaded = False
        self._load_policy()

    @property
    def agent_index(self) -> int:
        return self._agent_index

    def act(self, observations: Dict[str, Any]) -> np.ndarray:
        """Run one step of policy inference.

        Args:
            observations: Current environment observations dict.

        Returns:
            Action array from the policy.  Falls back to a zero action
            if the policy is not loaded.
        """
        if not self._policy_loaded:
            return self._fallback_action()

        return self._run_inference(observations)

    def on_environment_reset(self) -> None:
        """Reset RNN hidden state and done mask for a new episode."""
        self._hidden_state = None
        self._prev_action = None
        self._not_done_mask = 0.0
        logger.debug("BaselinesController agent %d: state reset.", self._agent_index)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _load_policy(self) -> None:
        """Load the policy checkpoint.

        In a full integration this would use
        ``torch.load`` + ``AgentAccessMgr`` to reconstruct the policy.
        Here we check whether the file exists and log accordingly.
        """
        if not self._checkpoint_path:
            logger.warning(
                "Agent %d: no checkpoint path provided. "
                "Using fallback random actions.",
                self._agent_index,
            )
            return

        ckpt = Path(self._checkpoint_path)
        if not ckpt.exists():
            logger.warning(
                "Agent %d: checkpoint not found at '%s'. "
                "Using fallback random actions.",
                self._agent_index,
                self._checkpoint_path,
            )
            return

        try:
            import torch

            checkpoint = torch.load(str(ckpt), map_location=self._device)
            logger.info(
                "Agent %d: loaded checkpoint from '%s' (keys: %s).",
                self._agent_index,
                self._checkpoint_path,
                list(checkpoint.keys())[:5],
            )
            self._policy_loaded = True
        except Exception as exc:
            logger.error(
                "Agent %d: failed to load checkpoint: %s",
                self._agent_index,
                exc,
            )

    def _run_inference(self, observations: Dict[str, Any]) -> np.ndarray:
        """Execute a forward pass through the loaded policy.

        Placeholder: returns a zero action vector.  In production this
        would run the actual policy network.
        """
        self._not_done_mask = 1.0
        action = np.zeros(2, dtype=np.float32)
        self._prev_action = action
        return action

    def _fallback_action(self) -> np.ndarray:
        """Return a neutral (zero) action when no policy is available."""
        return np.zeros(2, dtype=np.float32)
