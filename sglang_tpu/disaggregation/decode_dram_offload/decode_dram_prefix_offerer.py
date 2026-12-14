"""Decode side of the recall: offer the pushed prefix this decode holds in its
DRAM (HiCache host pool) back to the prefill that serves the session's next
turn, and keep it pinned until the prefill's read settled.

With a windowed speculative draft the offered window stands for the draft's
window too: the channel registers the DRAFT_SWA sidecar pages with the window
pages' ids when the prefill pulls (``_register_pull_locked``), and the pin
below is held until that read settled as well (it is one of the room's reads).
"""

from __future__ import annotations

import contextlib
from typing import Any, Dict, List

import torch.distributed as dist

from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang_tpu.disaggregation.decode_dram_offload.prefill_dram_victim_pusher import (
    diag_logging_on,
    log_diag,
)
from sglang_tpu.disaggregation.decode_dram_offload.radix_host_ops import (
    deepest_host_backed_path,
    first_host_gap,
    lock_host_path,
    offer_limit,
    prefix_radix_key,
    unlock_host_path,
)
from sglang_tpu.disaggregation.decode_dram_offload.rank_lockstep import (
    DramOffloadWorkerContext,
)
from sglang_tpu.pd_decode_swa_hicache import swa_window_restore


class DecodeDramPrefixOfferer:
    """Decode side: offer the pushed prefix a request's decode holds in RAM,
    and keep it pinned until queue ownership and the prefill's read end."""

    def __init__(self, ctx: DramOffloadWorkerContext, queue: Any) -> None:
        # ``queue`` is the transfer queue that owns a request once its
        # PULL_REQ is out.
        self._ctx = ctx
        self._queue = queue
        # The host locks of each room's offered path.
        self.offers: Dict[int, List[Any]] = {}
        # Rooms whose request left the queue; their pins wait for the read.
        self._released: set = set()
        self._diag = diag_logging_on(ctx.lockstep)

    def offer_host_prefix(self, decode_req: Any) -> None:
        """Pin and offer the host-held prefix of a request whose PULL_REQ is
        about to be sent."""
        ctx, req = self._ctx, decode_req.req
        if req.bootstrap_room in self.offers:
            return
        key = prefix_radix_key(
            req=req, num_tokens=offer_limit(req=req, page_size=ctx.page_size)
        )
        # Matching can split radix nodes but never starts a load-back. On a
        # hybrid model it counts the windows in host RAM for this match only.
        with swa_window_restore() if ctx.window_tokens else contextlib.nullcontext():
            match = ctx.cache.match_prefix(MatchPrefixParams(key=key))
        # The deepest matched prefix whose full KV, and window, is whole in
        # host RAM.
        node, pages, swa_pages = deepest_host_backed_path(
            ctx.cache,
            ctx.host_pool,
            match.best_match_node,
            swa_host_pool=ctx.swa_host_pool,
            window_tokens=ctx.window_tokens,
            page_size=ctx.page_size,
        )
        agreed = ctx.lockstep.agree([len(pages or ()), len(swa_pages)])
        if self._diag:
            self._log_offer(req, match.best_match_node, pages, agreed)
        if not agreed or not pages:
            return
        # The prefill reads pages of every node of the path.
        self.offers[req.bootstrap_room] = lock_host_path(ctx.cache, node)
        ctx.channel.offer_resident_prefix(req.bootstrap_room, pages, swa_pages)

    def _log_offer(self, req: Any, node_id: Any, pages: Any, agreed: bool) -> None:
        """The diagnostic line of one offer, from what ``offer_host_prefix``
        found; walks the matched path once, matches nothing."""
        matched, full_host, gap = first_host_gap(self._ctx.cache, node_id)
        offered = len(pages) * self._ctx.page_size if agreed and pages else 0
        if offered:
            reason = "-"
        elif not matched:
            reason = "no_match"
        elif pages:
            reason = "ranks_disagree"
        elif full_host:
            # The path to the gap is whole in host RAM, so no prefix of it
            # had its window there.
            reason = "window_missing"
        else:
            reason = "full_not_on_host"
        if gap is None:
            gap_fields = {"gap_at": "-", "gap_on_device": "-", "gap_pending": "-"}
        else:
            gap_fields = {
                "gap_at": full_host,
                "gap_on_device": int(
                    gap.component_data[ComponentType.FULL].value is not None
                ),
                "gap_pending": int(gap.write_through_pending_id is not None),
            }
        log_diag(
            "offer",
            room=req.bootstrap_room,
            rid=getattr(req, "rid", "na"),
            prompt=len(req.origin_input_ids),
            matched=matched,
            full_host=full_host,
            offered=offered,
            reason=reason,
            **gap_fields,
        )

    def settle_offers(self) -> None:
        """Close the offers of departed requests and unpin those whose read
        settled; every rank, every step."""
        self.close_departed_offers()
        self.unpin_settled_host_offers()

    def close_departed_offers(self) -> None:
        """Close the offers of requests that left the transfer queue.

        Queue membership and the deferred releases change in steps every rank
        agrees on, so every rank closes the same rooms in the same step. The
        pages stay pinned until the prefill's native read settles.
        """
        if len(self.offers) == len(self._released):
            return
        # Both are request lists: iterating one yields its requests.
        owned = {req.bootstrap_room for req in self._queue.queue}
        owned.update(req.bootstrap_room for req in self._queue._deferred_releases)
        for room in self.offers:
            if room not in owned and room not in self._released:
                # Close before the tree pin goes: a late PULL on the listener
                # must not register pages the queue relinquished.
                self._ctx.channel.release_prefix_offer(room)
                self._released.add(room)

    def unpin_settled_host_offers(self) -> None:
        """Unpin the closed offers whose read settled on every rank."""
        ctx = self._ctx
        ctx.channel.drain_host_reads()
        rooms = sorted(self._released)
        settled = ctx.lockstep.reduce(
            [[int(not ctx.channel.host_prefix_pending(room))] for room in rooms],
            dist.ReduceOp.MIN,
        )
        for room, (done,) in zip(rooms, settled):
            if done:
                unlock_host_path(ctx.cache, self.offers.pop(room))
                self._released.remove(room)

    def release_all(self) -> None:
        """Before a cache reset, which core issues only on an idle engine: no
        offer may still be pinned."""
        if self.offers:
            raise RuntimeError("host prefix offers are pinned; the engine is not idle")
