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


def _remaining(req):
    """Only use the prefix registered by D before the first send."""
    n = len(req.origin_input_ids)
    held = getattr(req, "disagg_decode_prefix_len", None)
    if (
        type(held) is not int
        or not 0 <= held <= n
        or getattr(req, "start_send_idx", held) != held
    ):
        return None
    return n - held


def _prefer_shorter_transfer(waiting, selected, key, limit):
    """Break a supply shortage within one peer, inside the original age bound.

    Charge the unsent suffix once in the same token units as LPF. For
    ordinary requests this ranks the registered prefix against the arrival
    handicap. Only bypass for a lower score and at most half as many unsent tokens.
    """
    pending = _remaining(selected)
    if not pending:
        return selected
    peer = _peer(selected)
    best, score = selected, key(selected)[1] + pending
    for req in waiting:
        if req is selected or req.arrival_seq is None or _peer(req) != peer:
            continue
        ordinary, rank = key(req)
        if not ordinary or rank > limit:
            continue
        remaining = _remaining(req)
        if remaining is None or remaining * 2 > pending:
            continue
        adjusted = rank + remaining
        if adjusted < score:
            best, score = req, adjusted
    return best


class DecodeService:
    def __init__(self, stages: int):
        # Keep the two most recent pipeline passes at each boundary. A turn
        # with many chunks should count once, like the slot it needs on D.
        self.boots = deque(maxlen=2 * stages)
        self.starts = deque(maxlen=2 * stages)
        self.reports = deque(maxlen=self.boots.maxlen)
        self.prefix_pair = None

    def reset(self):
        self.boots.clear()
        self.starts.clear()
        self.reports.clear()
        self.prefix_pair = None

    def bootstrap(self, req, margin: int | None = None):
        peer = _peer(req)
        if peer:
            self.boots.append(peer)
            # The last observation for a peer wins, including a missing
            # report. Expire it by admission count, without a wall clock.
            self.reports.append((peer, margin))
            req._pd_first_service = peer

    def checkpoint(self, req):
        peer = getattr(req, "_pd_first_service", None)
        if peer:
            req._pd_first_service = None
            self.starts.append(peer)

    def propose(self, waiting, key, tokens_per_arrival: int):
        """Only pass an ordinary LPF head within the two windows' age budget."""
        self.prefix_pair = None
        if (
            len(waiting) < 2
            or tokens_per_arrival <= 0
            or len(self.boots) < self.boots.maxlen
            or len(self.starts) < self.starts.maxlen
        ):
            return None
        gap = Counter(self.boots)
        gap.subtract(self.starts)
        reports = dict(self.reports)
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
            here, there = reports.get(peer), reports.get(other)
            if here is not None and there is not None:
                # Negative means unfilled rows. Prefer the less supplied
                # peer and leave ties in LPF order. A report is never a
                # reservation, permission to run or a reason to wait.
                if there >= here:
                    continue
            elif not gap[peer] < 0 < gap[other]:
                # Fall back to producer-side history for legacy peers.
                continue
            _, candidate = key(req)
            if candidate <= limit and (best_rank is None or candidate < best_rank):
                best = req
                best_rank = candidate
        # Keep the peer selected above, even when all requests share a peer.
        selected = best if best is not None else head
        margin = reports.get(_peer(selected))
        if margin is not None and margin < 0:
            faster = _prefer_shorter_transfer(waiting, selected, key, limit)
            if faster is not selected:
                self.prefix_pair = head.arrival_seq, faster.arrival_seq
                best = faster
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
