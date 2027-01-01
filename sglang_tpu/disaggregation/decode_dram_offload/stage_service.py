"""Bounded LPF preference for an under-served decode, decided on stage zero.

Only the first stage consults bootstrap metadata. The choice, if any, rides
the existing per-iteration release message as two arrival sequence numbers.
Neither endpoint identities nor clocks leave the stage. No transfer votes,
page reservations or chunk continuations are changed here.
"""

from __future__ import annotations

from collections import Counter, deque
from typing import Any

# Distinct from both integer transfer IDs and the offload's standing votes.
_MARK = "pp-lpf:"


def _peer(req: Any) -> str | None:
    peers = getattr(req, "_pd_victim_decode_peer", None)
    # Rank zero is a stable representative across requests to one decode.
    # Incomplete registration provides no evidence about other peers.
    return peers[1].get(0) if peers else None


class DecodeService:
    def __init__(self, stages: int):
        # Keep the two most recent pipeline passes at each boundary. A turn
        # with many chunks should count once, like the slot it needs on D.
        self.boots = deque(maxlen=2 * stages)
        self.starts = deque(maxlen=2 * stages)
        self.reports = deque(maxlen=self.boots.maxlen)
        self._supply: dict[str, int] = {}

    def reset(self):
        self.boots.clear()
        self.starts.clear()
        self.reports.clear()
        self._supply.clear()

    def bootstrap(self, req, margin: int | None = None):
        peer = _peer(req)
        if peer:
            oldest = self.boots[0] if self.boots else None
            self.boots.append(peer)
            if oldest and oldest not in self.boots:
                self._supply.pop(oldest, None)
            if margin is None:
                self._supply.pop(peer, None)
            else:
                # A first checkpoint can still need more chunks or a transfer.
                # Rank halfway between none and all of these starts reaching
                # decode. Count confirmed rows twice, in-flight starts once.
                self._supply[peer] = 2 * margin
            # The last observation for a peer wins, including a missing
            # report. Expire it by admission count, without a wall clock.
            self.reports.append((peer, margin))
            req._pd_first_service = peer

    def checkpoint(self, req):
        peer = getattr(req, "_pd_first_service", None)
        if peer:
            req._pd_first_service = None
            self.starts.append(peer)
            if peer in self._supply:
                self._supply[peer] += 1

    def propose(self, waiting, key, tokens_per_arrival: int):
        """Only pass an ordinary LPF head within the two windows' age budget."""
        if (
            len(waiting) < 2
            or tokens_per_arrival <= 0
            or len(self.boots) < self.boots.maxlen
            or len(self.starts) < self.starts.maxlen
        ):
            return None
        gap = Counter(self.boots)
        gap.subtract(self.starts)
        if len(gap) < 2:
            return None
        head = min(waiting, key=key)
        peer = _peer(head)
        ordinary, rank = key(head)
        if not ordinary or not peer or head.arrival_seq is None:
            return None
        limit = rank + (len(self.boots) + len(self.starts)) * tokens_per_arrival
        best = None
        best_rank = None
        for req in waiting:
            other = _peer(req)
            if not other or peer == other or req.arrival_seq is None:
                continue
            here, there = self._supply.get(peer), self._supply.get(other)
            if here is not None and there is not None:
                # Leave equal estimates in LPF order.
                if there >= here:
                    continue
            elif not gap[peer] < 0 < gap[other]:
                # Fall back to producer-side history for legacy peers.
                continue
            _, candidate = key(req)
            if candidate <= limit and (best_rank is None or candidate < best_rank):
                best = req
                best_rank = candidate
        if best is not None:
            return f"{_MARK}{head.arrival_seq}:{best.arrival_seq}"
        return None


def receive(consensus):
    for k in consensus:
        if isinstance(k, str) and k.startswith(_MARK):
            _, first, prefer = k.split(":")
            return int(first), int(prefer)
    return None


def apply(order, pair):
    """Never pick a replacement if an abort invalidated the choice."""
    if len(order) < 2 or order[0].arrival_seq != pair[0]:
        return False
    for i, req in enumerate(order):
        if i and req.arrival_seq == pair[1]:
            order.insert(0, order.pop(i))
            return True
    return False
