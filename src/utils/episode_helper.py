"""
Episode management utilities.

Provides helpers for selecting, shuffling, and iterating over episode
datasets — a common need in HITL experiments where episode ordering
may be randomised or capped.
"""

from __future__ import annotations

import logging
import random
from typing import List, Optional

logger = logging.getLogger(__name__)


class EpisodeHelper:
    """Manages the sequence of episodes for a session.

    Args:
        episode_ids: Full list of episode identifiers available in the
            dataset.
        max_episodes: Optional cap on the number of episodes to run.
        shuffle: Whether to randomise episode order.
        seed: Random seed for reproducibility when *shuffle* is True.
    """

    def __init__(
        self,
        episode_ids: Optional[List[str]] = None,
        max_episodes: Optional[int] = None,
        shuffle: bool = False,
        seed: int = 42,
    ) -> None:
        self._all_ids = list(episode_ids or [])
        if shuffle:
            rng = random.Random(seed)
            rng.shuffle(self._all_ids)
        if max_episodes is not None:
            self._all_ids = self._all_ids[:max_episodes]

        self._index = 0
        logger.info(
            "EpisodeHelper: %d episodes (shuffle=%s, seed=%d).",
            len(self._all_ids),
            shuffle,
            seed,
        )

    @property
    def total_episodes(self) -> int:
        return len(self._all_ids)

    @property
    def current_index(self) -> int:
        return self._index

    @property
    def current_episode_id(self) -> Optional[str]:
        if 0 <= self._index < len(self._all_ids):
            return self._all_ids[self._index]
        return None

    @property
    def has_next(self) -> bool:
        return self._index < len(self._all_ids)

    def advance(self) -> Optional[str]:
        """Move to the next episode and return its ID, or ``None``."""
        self._index += 1
        return self.current_episode_id

    def reset(self) -> None:
        """Reset to the first episode."""
        self._index = 0
