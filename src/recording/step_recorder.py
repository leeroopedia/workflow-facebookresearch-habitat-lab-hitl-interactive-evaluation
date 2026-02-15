"""
Per-step data recorder following the hierarchical recording pattern.

Provides :class:`StepRecorder` for capturing per-step dictionaries and
:class:`NestedRecorder` for scoped sub-recordings.  A :class:`NullRecorder`
no-op variant is used when data collection is disabled.

This mirrors ``habitat-hitl/habitat_hitl/core/serialize_utils.py``.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class BaseRecorder(ABC):
    """Abstract recorder interface."""

    @abstractmethod
    def record(self, key: str, value: Any) -> None:
        """Store a key-value pair for the current step."""

    @abstractmethod
    def get_nested_recorder(self, key: str) -> "BaseRecorder":
        """Return a sub-recorder scoped under *key*."""

    @abstractmethod
    def finish_step(self) -> None:
        """Finalise the current step and start a new one."""

    @abstractmethod
    def reset(self) -> None:
        """Clear all recorded data."""


class NullRecorder(BaseRecorder):
    """No-op recorder for when data collection is disabled."""

    def record(self, key: str, value: Any) -> None:
        pass

    def get_nested_recorder(self, key: str) -> "NullRecorder":
        return self

    def finish_step(self) -> None:
        pass

    def reset(self) -> None:
        pass


class NestedRecorder(BaseRecorder):
    """Scoped recorder that writes into a parent dict under a fixed key.

    Args:
        parent_dict: The mutable dict this recorder writes into.
        key: The key in *parent_dict* under which nested data is stored.
    """

    def __init__(self, parent_dict: Dict[str, Any], key: str) -> None:
        self._parent = parent_dict
        self._key = key
        if key not in self._parent:
            self._parent[key] = {}

    def record(self, key: str, value: Any) -> None:
        self._parent[self._key][key] = value

    def get_nested_recorder(self, key: str) -> "NestedRecorder":
        target = self._parent[self._key]
        return NestedRecorder(target, key)

    def finish_step(self) -> None:
        pass  # nested recorders don't manage step boundaries

    def reset(self) -> None:
        self._parent[self._key] = {}


class StepRecorder(BaseRecorder):
    """Records per-step dictionaries into a list.

    Each call to :meth:`record` writes into the current partial step
    dict.  :meth:`finish_step` appends the partial dict to the steps
    list and starts a new one.

    Example::

        recorder = StepRecorder()
        recorder.record("action", [0.5, -0.3])
        recorder.record("reward", 1.0)
        recorder.finish_step()

        recorder.record("action", [0.0, 0.1])
        recorder.finish_step()

        print(recorder.steps)
        # [{"action": [0.5, -0.3], "reward": 1.0}, {"action": [0.0, 0.1]}]
    """

    def __init__(self) -> None:
        self._partial_step: Dict[str, Any] = {}
        self._steps: List[Dict[str, Any]] = []

    @property
    def steps(self) -> List[Dict[str, Any]]:
        """All completed step records."""
        return self._steps

    @property
    def num_steps(self) -> int:
        return len(self._steps)

    def record(self, key: str, value: Any) -> None:
        self._partial_step[key] = value

    def get_nested_recorder(self, key: str) -> NestedRecorder:
        return NestedRecorder(self._partial_step, key)

    def finish_step(self) -> None:
        if self._partial_step:
            self._steps.append(self._partial_step)
        self._partial_step = {}

    def reset(self) -> None:
        self._partial_step = {}
        self._steps = []
        logger.debug("StepRecorder reset.")
