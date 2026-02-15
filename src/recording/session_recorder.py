"""
Session-level data recorder for HITL experiments.

Captures high-level session and episode metadata (timing, user
connections, task completion) on top of the per-step data handled
by :class:`~src.recording.step_recorder.StepRecorder`.

Mirrors ``examples/hitl/rearrange_v2/session_recorder.py``.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class ConnectionRecord:
    """Record of a remote client connection."""

    user_id: int
    connected_at: float
    disconnected_at: Optional[float] = None


@dataclass
class EpisodeRecord:
    """Metadata for a single recorded episode."""

    episode_index: int
    episode_id: str = ""
    scene_id: str = ""
    dataset: str = ""
    start_timestamp: float = 0.0
    end_timestamp: float = 0.0
    finished: bool = False
    task_percent_complete: float = 0.0
    frame_count: int = 0
    user_index_to_agent_index_map: Dict[int, int] = field(default_factory=dict)
    episode_info: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SessionRecord:
    """Metadata for a complete HITL session."""

    episode_indices: List[int] = field(default_factory=list)
    session_error: Optional[str] = None
    start_timestamp: float = 0.0
    end_timestamp: float = 0.0
    config: Dict[str, Any] = field(default_factory=dict)
    frame_count: int = 0
    connection_records: Dict[int, ConnectionRecord] = field(default_factory=dict)


class SessionRecorder:
    """High-level recorder that tracks session and episode data.

    Args:
        config: Application config dict (stored in session metadata).
        episode_indices: List of episode indices to run.
        connection_records: Mapping from user id to connection record.
    """

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        episode_indices: Optional[List[int]] = None,
        connection_records: Optional[Dict[int, ConnectionRecord]] = None,
    ) -> None:
        self._config = config or {}
        self._episode_indices = episode_indices or []
        self._connection_records = connection_records or {}

        self._session = SessionRecord(
            episode_indices=list(self._episode_indices),
            start_timestamp=time.time(),
            config=self._config,
            connection_records=self._connection_records,
        )

        self._episodes: List[EpisodeRecord] = []
        self._current_episode: Optional[EpisodeRecord] = None
        self._total_frames: int = 0

    def start_episode(
        self,
        episode_index: int,
        episode_id: str = "",
        scene_id: str = "",
        dataset: str = "",
    ) -> None:
        """Begin recording a new episode.

        Args:
            episode_index: Numeric index of the episode.
            episode_id: Unique identifier string.
            scene_id: Scene asset identifier.
            dataset: Dataset name.
        """
        self._current_episode = EpisodeRecord(
            episode_index=episode_index,
            episode_id=episode_id,
            scene_id=scene_id,
            dataset=dataset,
            start_timestamp=time.time(),
        )
        logger.info("Session recorder: started episode %d.", episode_index)

    def end_episode(
        self,
        finished: bool = True,
        task_percent_complete: float = 0.0,
    ) -> None:
        """Finalise the current episode.

        Args:
            finished: Whether the episode completed normally.
            task_percent_complete: Final task completion fraction.
        """
        if self._current_episode is None:
            logger.warning("end_episode called with no active episode.")
            return

        self._current_episode.end_timestamp = time.time()
        self._current_episode.finished = finished
        self._current_episode.task_percent_complete = task_percent_complete
        self._episodes.append(self._current_episode)

        logger.info(
            "Session recorder: ended episode %d (finished=%s, completion=%.1f%%).",
            self._current_episode.episode_index,
            finished,
            task_percent_complete * 100,
        )
        self._current_episode = None

    def record_frame(self) -> None:
        """Increment the frame counter for the current episode."""
        if self._current_episode is not None:
            self._current_episode.frame_count += 1
        self._total_frames += 1

    def get_session_record(self) -> SessionRecord:
        """Return the finalised session record."""
        self._session.end_timestamp = time.time()
        self._session.frame_count = self._total_frames
        return self._session

    def get_episode_records(self) -> List[EpisodeRecord]:
        """Return all recorded episodes."""
        return list(self._episodes)
