"""
Remote client state management for headless HITL sessions.

Tracks connected WebSocket clients, maps them to agent indices, and
manages connection/disconnection events.  In the reference
implementation this is handled by
``habitat-hitl/habitat_hitl/core/remote_client_state.py``.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class ClientInfo:
    """Metadata for a single connected remote client."""

    client_id: int
    user_index: int
    agent_index: int
    connected_at: float = field(default_factory=time.time)
    is_ready: bool = False


class RemoteClientState:
    """Manages the set of connected remote clients.

    Args:
        max_clients: Maximum number of simultaneous clients allowed.
        on_client_connected: Optional callback fired when a client
            connects.
        on_client_disconnected: Optional callback fired when a client
            disconnects.
    """

    def __init__(
        self,
        max_clients: int = 1,
        on_client_connected: Optional[Callable[[int], None]] = None,
        on_client_disconnected: Optional[Callable[[int], None]] = None,
    ) -> None:
        self._max_clients = max_clients
        self._clients: Dict[int, ClientInfo] = {}
        self._next_user_index: int = 0
        self._on_connected = on_client_connected
        self._on_disconnected = on_client_disconnected

    @property
    def connected_client_count(self) -> int:
        """Number of currently connected clients."""
        return len(self._clients)

    @property
    def all_clients_ready(self) -> bool:
        """Whether all connected clients have signalled readiness."""
        if not self._clients:
            return False
        return all(c.is_ready for c in self._clients.values())

    def get_client(self, client_id: int) -> Optional[ClientInfo]:
        return self._clients.get(client_id)

    def connect_client(
        self,
        client_id: int,
        agent_index: int = 0,
    ) -> bool:
        """Register a new client connection.

        Args:
            client_id: Unique identifier for the client.
            agent_index: Agent this client will control.

        Returns:
            ``True`` if the client was accepted, ``False`` if the
            server is full.
        """
        if len(self._clients) >= self._max_clients:
            logger.warning(
                "Client %d rejected: max clients (%d) reached.",
                client_id,
                self._max_clients,
            )
            return False

        info = ClientInfo(
            client_id=client_id,
            user_index=self._next_user_index,
            agent_index=agent_index,
        )
        self._clients[client_id] = info
        self._next_user_index += 1

        logger.info(
            "Client %d connected (user %d, agent %d). Total: %d/%d",
            client_id,
            info.user_index,
            agent_index,
            len(self._clients),
            self._max_clients,
        )

        if self._on_connected:
            self._on_connected(client_id)
        return True

    def disconnect_client(self, client_id: int) -> None:
        """Remove a client."""
        info = self._clients.pop(client_id, None)
        if info is None:
            return

        logger.info(
            "Client %d disconnected (user %d). Total: %d/%d",
            client_id,
            info.user_index,
            len(self._clients),
            self._max_clients,
        )

        if self._on_disconnected:
            self._on_disconnected(client_id)

    def set_client_ready(self, client_id: int, ready: bool = True) -> None:
        """Update a client's readiness flag."""
        info = self._clients.get(client_id)
        if info:
            info.is_ready = ready
