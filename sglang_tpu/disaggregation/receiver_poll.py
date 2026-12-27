# SPDX-License-Identifier: Apache-2.0
"""Share a native completion scan across the rooms of one PP decode poll.

Adapted from the batch drain in sgl-project/sglang-torchtpu#3112. Scope
only receiver polls, so direct drains, host reads and senders stay independent.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    from sglang_tpu.disaggregation.raiden.receiver import RaidenKVReceiver


logger = logging.getLogger(__name__)
_pass = threading.local()


def poll_receivers(original_fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Fresh scope per queue pass, even on recursion or after an exception."""
    outer = getattr(_pass, "seen", None)
    _pass.seen = {}
    try:
        return original_fn(*args, **kwargs)
    finally:
        _pass.seen = outer


def drain_receiver(receiver: RaidenKVReceiver) -> None:
    """Keep one snapshot for distinct rooms on the same manager.

    Polling the same room again is a progress check. Refresh it, and also
    refresh before a possible timeout so a just-landed room can still succeed.
    No room status, deadline or admission result is cached.
    """
    manager = receiver.kv_mgr
    seen = getattr(_pass, "seen", None)
    if seen is None or getattr(manager, "_pipeline", None) is None:
        manager._drain_engine()
        return

    room = receiver.bootstrap_room
    rooms = seen.get(manager)
    if rooms is not None and room not in rooms:
        if receiver.init_time is None:
            deadline = receiver._handshake_start + receiver._handshake_timeout
        else:
            deadline = receiver.init_time + manager.waiting_timeout
        if time.time() < deadline:
            if not getattr(manager, "_reported_shared_poll", False):
                manager._reported_shared_poll = True
                logger.info("Raiden pipeline receiver shared its first completion scan")
            rooms.add(room)
            return
    manager._drain_engine()
    # A failed drain must never count as a completed scan.
    seen[manager] = {room}
