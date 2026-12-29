# SPDX-License-Identifier: Apache-2.0
"""Load the next queued requests' host prefixes while a PP prefill stage waits.

Why: on the PP prefill a request whose matched prefix is on host is loaded back
     at batch formation. Its room is made there (eviction, the wait for a
     victim's backup, the wait for the forwards in flight to release held
     pages) and the batch's forward then waits for the host-to-device copy. All
     of it runs between a stage receiving its activations and launching, with
     nothing of this request on the device, while the same stage later sits in
     the wait for an older micro-batch's result.
How: with the buffered hand-off, right before that result wait
     (``event_loop_pp_disagg_prefill``), ``PPLoadAhead.step`` takes the first
     requests of the waiting queue, as many as the batch just formed held, and
     for one whose matched prefix has Full KV on host runs the cache's own
     ``load_back`` on the matched node and issues the copy. The room is made by
     that call's unmodified eviction and the copy runs under the forwards in
     flight. ``land`` then blocks on this stage's copy, after the result wait and
     before the result is processed. From there the nodes are ordinary device
     nodes: the request matches them on device at the next formation, loads
     nothing, and its batch carries no load to wait for.

Rules (the reasons are next to each check):
  * Nothing reads a loaded page before it has landed on that stage. The nodes
    are device-visible in the tree from the issue, so ``land`` comes before the
    first thing that could read one (a result's insert, a transfer send, the
    next formation). The wait is this stage's own event, as ``loading_check`` on
    the later stages already waits; no tree state depends on it.
  * Every stage takes the same decision at the same iteration: ``step`` runs at
    one point of the iteration and reads the waiting queue and its order, the
    tree, the size of the batch just formed, the load ack queue (reaped from the
    count stage 0 passes down) and counters kept here. No clock, no event state
    and nothing of the KV free fence enters a decision.
  * No extra victims: the room is the eviction ``load_back`` runs for its own
    pages, the one the eager path runs for the same load at admission, in the
    same victim order. The request's new tokens are priced by its admission, as
    before.
  * Nothing is admitted or reserved for the request. Its loaded prefix is pinned
    (a lock on the anchor) so the passes before its admission do not evict it;
    the pin is dropped when the request leaves the queue (admitted, aborted,
    retried under a new object), when a pass could not launch for lack of
    memory, and after one turn of the micro-batch ring. A request is loaded
    ahead at most once, so a prefix evicted again is left to admission.
  * It runs after this iteration's launch, only when a
    result wait follows, and not when the pass was short of memory.
Only the PP P/D prefill loop with the buffered hand-off attaches one; every other
loop keeps ``pp_load_ahead = None``. No L3 storage, linker, buffer-mode host
pipeline or request state (mamba) slots.
Upstream PR or issue: sgl-project/sglang-torchtpu#2851 (the non-pipeline prefill
passes over such a request instead; its room test and free-ahead read the KV free
fence, which the stages of a pipeline do not share).
Remove when: core loads queued requests' host prefixes ahead of admission.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterable
from itertools import islice
from typing import TYPE_CHECKING, Any

from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams
from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool
from sglang.srt.mem_cache.kv.plan import TREE_STATE

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

logger = logging.getLogger(__name__)

# Arbitrary; one counters line a minute while anything was loaded or dropped.
_STATS_LOG_INTERVAL_S = 60.0


def _host_match(cache: UnifiedRadixCache, req: Req):
    """The match a load-back for queued ``req`` anchors on when its matched prefix
    has Full KV on host; None otherwise. Writes nothing to ``req``.

    The match is the one ``matched_prefix_len`` (schedule_policy) makes for a
    waiting request on every pass: it refreshes the path's recency and may split
    a node, as the admission's own match will."""
    from sglang.srt.environ import envs
    from sglang.srt.mem_cache.common import _req_radix_key

    if (
        getattr(req, "session", None) is not None
        or getattr(req, "positional_embed_overrides", None) is not None
        or envs.SGLANG_RADIX_FORCE_MISS.get()
    ):
        return None
    token_ids = req.origin_input_ids + req.output_ids
    if len(token_ids) < 2:
        return None
    # Match only the prefix that admission could actually reuse. A logprob
    # request can cap this well before the end of the prompt.
    limit = req._compute_max_prefix_len(len(token_ids))
    if limit <= 0:
        return None
    result = cache.match_prefix(
        MatchPrefixParams(
            key=_req_radix_key(cache, req, token_ids, max_prefix_len=limit)
        )
    )
    if result.host_hit_length <= 0:
        return None
    return result


def host_prefix_anchor(cache: UnifiedRadixCache, req: Req) -> int | None:
    match = _host_match(cache, req)
    return match.best_match_node if match is not None else None


def _quota(cache, match, reserve: int) -> int:
    """Full-token limit, or zero if either pool would starve the next pass.

    Budget from logical allocator counts, including pages held by the TPU
    free fence. Its locally completed events are not identical across PP
    stages. Recalculate for every candidate after the preceding load pins
    its path. Device-resident ancestors are charged by load_back itself.
    """
    return _headroom(cache, *_demand(match), reserve)


def _demand(match) -> tuple[int, int]:
    return int(match.host_hit_length), sum(match.window_host_hit_lengths.values())


def _headroom(cache, need: int, window_need: int, reserve: int) -> int:
    """Test recorded demand without touching the radix tree or its LRU."""
    allocator = cache.token_to_kv_pool_allocator
    full = getattr(allocator, "full_attn_allocator", allocator)
    window = getattr(allocator, "swa_attn_allocator", None)
    quota = int(full.available_size()) + cache.full_evictable_size() - reserve
    if window_need:
        if window is None:
            return 0
        if getattr(full, "held_pages", None) is not None and full.held_pages is getattr(
            window, "held_pages", None
        ):
            # Shared pages: SWA consumes full-pool rows too.
            quota -= window_need * int(getattr(window, "_pages_per_id", 1))
        else:
            available = int(window.available_size()) + cache.window_evictable_size(
                BaseSWAKVPool.WINDOW_SUB_POOL
            )
            if available < window_need + 2 * cache.page_size:
                return 0
    return quota if quota >= need else 0


class _Pin:
    """A loaded prefix kept for a queued request until it is admitted."""

    __slots__ = ("age", "dec_params", "node_id", "req")

    def __init__(self, req: Req, node_id: int, dec_params: Any) -> None:
        self.req = req
        self.node_id = node_id
        self.dec_params = dec_params
        # Iterations since the load was issued.
        self.age = 0


class PPLoadAhead:
    """Issues host load-backs for the head of the waiting queue of a PP stage."""

    def __init__(
        self, *, cache: UnifiedRadixCache, turn: int, reserve_tokens: int = 0
    ) -> None:
        self.reserve_tokens = reserve_tokens
        self.num_quota_skips = 0
        self._wait_seconds = 0.0
        self._cache = cache
        # Iterations a pin may last: one turn of the micro-batch ring, after
        # which every batch formed before the load has had its result processed.
        self.turn = max(1, int(turn))
        self._pins: list[_Pin] = []
        # Requests already loaded ahead or found to need no load, by object, so a
        # retry under the same rid is a new request. Pruned to the waiting queue.
        self._tried: dict[int, Req] = {}
        # A quota refusal happens before load_back. Retain only the two
        # token counts, never a cached match or a node ID. The request is
        # held in _tried until it leaves the queue, so its ID stays unique.
        self._deferred: dict[int, tuple[int, int]] = {}
        self.num_recovered = 0
        # This stage's completion events of the copies issued and not yet landed.
        self._events: list = []
        # The cache's receipts, replaced by a cache reset: pins of the old tree
        # are then gone with it.
        self._receipts = cache.ongoing_load_back
        self.num_resets = 0
        self.num_loads = 0
        self.num_tokens = 0
        self.num_declined = 0
        self.num_left_queue = 0
        self.num_blocked = 0
        self.num_expired = 0
        self._stats_since = time.monotonic()
        self._stats_logged = (0, 0, 0, 0, 0, 0)

    # ----- reads ----------------------------------------------------------------

    @property
    def num_pins(self) -> int:
        return len(self._pins)

    @property
    def pinned_node_ids(self) -> tuple[int, ...]:
        return tuple(pin.node_id for pin in self._pins)

    # ----- the two calls of an iteration -----------------------------------------

    def step(
        self,
        waiting_queue: Iterable[Req],
        *,
        formed: int,
        blocked: bool,
        result_wait: bool,
    ) -> int:
        """Once an iteration, after its launch. ``formed``: requests in the batch
        this iteration formed (0: none); ``blocked``: its pass refused a
        request for memory, or parked the continuing chunk;
        ``result_wait``: the loop is about to wait for an older micro-batch's
        result. Returns the loads issued."""
        if self._cache.ongoing_load_back is not self._receipts:
            # The cache was reset (a flush, applied by every stage at the same
            # iteration): the tree the pins lock no longer exists.
            self._receipts = self._cache.ongoing_load_back
            self._pins = []
            self._tried = {}
            self._deferred.clear()
            self.num_resets += 1
        self._drop_pins(waiting_queue, blocked=blocked)
        loads = 0
        # Only under a result wait, where the work overlaps the forwards in
        # flight, and never when memory is what the running requests lack.
        if result_wait and not blocked:
            loads = self._load(waiting_queue, max(1, formed) - len(self._pins))
        self._maybe_log()
        return loads

    def land(self) -> None:
        """Block until every copy ``step`` issued has landed on this stage. Call
        after the result wait and before anything reads the tree's device pages."""
        events, self._events = self._events, []
        if events:
            start = time.monotonic()
            for event in events:
                event.synchronize()
            self._wait_seconds += time.monotonic() - start

    # ----- internals ------------------------------------------------------------

    def _drop_pins(self, waiting_queue: Iterable[Req], *, blocked: bool) -> None:
        if not self._pins and not self._tried:
            return
        queued = {id(req) for req in waiting_queue}
        self._tried = {key: req for key, req in self._tried.items() if key in queued}
        for key in tuple(self._deferred):
            if key not in queued:
                del self._deferred[key]
        kept = []
        for pin in self._pins:
            pin.age += 1
            if id(pin.req) not in queued:
                # Admitted (it holds its own lock on the prefix now), aborted, or
                # replaced by a retry: nothing else of it exists to release.
                self.num_left_queue += 1
            elif blocked:
                self.num_blocked += 1
            elif pin.age > self.turn:
                self.num_expired += 1
            else:
                kept.append(pin)
                continue
            self._cache.dec_lock_ref(pin.node_id, pin.dec_params)
        self._pins = kept

    def _load(self, waiting_queue: Iterable[Req], slots: int) -> int:
        cache = self._cache
        controller = cache.cache_controller
        if (
            slots <= 0
            or cache.disable
            or controller is None
            # A load queued by someone else would be issued with ours.
            or controller.load_queue
            # Acks are reaped in step on every stage, so every stage agrees; with
            # a free slot the issue does not wait for an older copy.
            or not cache.has_free_load_back_slot()
        ):
            return 0
        loads = 0
        acks = len(controller.ack_load_queue)
        try:
            # The requests the next pass reaches first, in its order.
            for req in islice(waiting_queue, slots):
                key = id(req)
                pending = self._deferred.get(key)
                if pending is not None:
                    # Rematch at most once after enough logical space returns.
                    # Re-reading the tree on every pass would change recency.
                    if not _headroom(cache, *pending, self.reserve_tokens):
                        # Keep scanning the same bounded queue prefix as
                        # when this request was simply marked as tried.
                        continue
                    del self._deferred[key]
                elif key in self._tried:
                    continue
                self._tried[key] = req
                match = _host_match(cache, req)
                if match is None:
                    continue
                node_id = match.best_match_node
                quota = _quota(cache, match, self.reserve_tokens)
                if not quota:
                    if pending is None:
                        self._deferred[key] = _demand(match)
                    self.num_quota_skips += 1
                    self.num_declined += 1
                    # Preserve queue order. Stop at the first host hit that
                    # needs the headroom reserved for the next prefill.
                    break
                # The eager path's own call: it locks the path, evicts for the
                # pages the load takes, allocates them, commits the nodes and
                # leaves a receipt that keeps them locked until the ack.
                if not cache.load_back(node_id, mem_quota=quota):
                    self.num_declined += 1
                    continue
                if pending is not None:
                    self.num_recovered += 1
                self._pins.append(
                    _Pin(req, node_id, cache.inc_lock_ref(node_id).to_dec_params())
                )
                loads += 1
        finally:
            # A load that was queued is always issued: its nodes are in the tree.
            if loads > 0:
                cache.ready_to_load_host_cache()
                if len(controller.ack_load_queue) == acks + 1:
                    ack = controller.ack_load_queue[-1]
                    self._events.append(ack.finish_event)
                    self.num_tokens += int(ack.num_tokens)
                self.num_loads += loads
        return loads

    def _maybe_log(self) -> None:
        # A stage-local clock, for the log line only.
        now = time.monotonic()
        if now - self._stats_since < _STATS_LOG_INTERVAL_S:
            return
        stats = (
            self.num_loads,
            self.num_tokens,
            self.num_declined,
            self.num_left_queue,
            self.num_blocked,
            self.num_expired,
        )
        delta = tuple(a - b for a, b in zip(stats, self._stats_logged))
        if any(delta):
            logger.info(
                "PP load-ahead cumulative: quota skips %d, uncovered copy wait %.3f s, recovered %d",
                self.num_quota_skips,
                self._wait_seconds,
                self.num_recovered,
            )
            logger.info(
                "PP load-ahead over %.0fs: loads %d / %d tok, load_back declined "
                "%d; pins dropped: request left the queue %d, pass short of "
                "memory %d, after %d iterations %d; pinned now %d",
                now - self._stats_since,
                *delta[:5],
                self.turn,
                delta[5],
                len(self._pins),
            )
        self._stats_since = now
        self._stats_logged = stats


def load_ahead_unsupported_reason(cache: Any) -> str | None:
    """Why ``cache`` cannot load ahead, or None."""
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

    from sglang_tpu.tpu_dma_hybrid_cache_controller import TpuDMAHybridCacheController

    if not isinstance(cache, UnifiedRadixCache) or cache.disable:
        return "it needs the unified radix cache"
    if not isinstance(cache.cache_controller, TpuDMAHybridCacheController):
        return "it needs the TPU DMA host cache"
    if cache.enable_storage or cache.linker is not None:
        return "it does not support L3 storage or an external linker"
    if cache.buffer_pipeline is not None:
        return "it does not support the buffer-mode host pipeline"
    if cache.slot_id(TREE_STATE) is not None:
        return "it does not load request state (mamba) slots"
    return None


def attach_pp_load_ahead(scheduler: Any) -> PPLoadAhead | None:
    """The load-ahead of ``scheduler``'s PP P/D prefill loop, or None when the
    stages hand off in lockstep or the cache cannot load ahead."""
    if not scheduler._pp_hands_off_after_launch():
        return None
    reason = load_ahead_unsupported_reason(getattr(scheduler, "tree_cache", None))
    if reason is not None:
        logger.info("PP load-ahead is off: %s.", reason)
        return None
    reserve = max(
        2 * scheduler.tree_cache.page_size,
        int(getattr(scheduler, "chunked_prefill_size", 0) or 0),
    )
    load_ahead = PPLoadAhead(
        cache=scheduler.tree_cache, turn=scheduler.pp_loop_size, reserve_tokens=reserve
    )
    logger.info(
        "PP load-ahead: queued requests' host prefixes are loaded under the "
        "result wait and pinned for at most %d iterations.",
        load_ahead.turn,
    )
    return load_ahead
