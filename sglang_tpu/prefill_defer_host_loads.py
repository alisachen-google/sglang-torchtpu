# SPDX-License-Identifier: Apache-2.0
"""Do not hold a prefill batch for one request's host load-back making room.

Why: under ``--hicache-write-policy write_back`` a queued request whose matched
     prefix is on host is loaded back at batch formation. Its room is made right
     there: the load evicts, a victim without a host copy is backed up, and the
     scheduler thread waits for the acknowledgement (about 190 ms measured) before
     the pages are freed; or the copy targets are pages the KV free fence still
     holds and the allocation waits for the running forward. Every request behind
     it in the queue waits too, and once the running forward ends the chips have
     nothing to run although most queued requests needed no host load at all.
How: ``SGLANG_TPU_PREFILL_DEFER_HOST_LOADS=1`` (off by default) on a P/D prefill
     with the TPU write_back copy-ahead cache. In ``PrefillAdder.add_one_req``,
     just before the budget's ``prepare_load_back``, ``HostLoadDeferral
     .should_defer_load`` asks, from counts only, whether the load would run now
     without evicting and without waiting for a forward. If not, the request is
     passed over (the scheduler's admission loop goes on to the next candidate
     instead of ending the pass) and its room is asked of the copy-ahead window
     (``WriteBackCopyAhead.room_demand_tokens``): the victims its own eviction
     would have taken are copied now without waiting, and the free-ahead walk
     demotes them at the HiCache poll once their copies carry the acknowledgement
     of every rank. A later pass finds the room free and admits the request by the
     unmodified path. Nothing of the request is loaded, reserved, locked or made
     visible while it is passed over: it is a queued request like any other.

Rules (the reasons are next to each check):
  * Page safety is that of the paths used, none of which is changed: a victim
    leaves the device only in ``WriteBackCopyAhead.free_ahead`` (host copy
    complete, acknowledged on every rank, unlocked, out of every running
    forward's reach), a copy is issued by ``refill`` under the node lock it holds
    until the ack, and the load itself, its copy targets and the forward that
    waits for it are the unmodified admission of a later pass.
  * Every decision reads state every rank shares: the waiting queue and its
    order, the tree, the allocators' free and held page counts (held pages change
    only when a forward is formed or its result processed), the pass counter kept
    here, and, through ``free_ahead``, acks reaped from the MIN-reduced count. No
    clock and no local event enters a decision; the clock is for the log line.
  * No starvation: a request is passed over in at most ``max_passes`` formation
    passes (``SGLANG_TPU_PREFILL_DEFER_HOST_LOADS_MAX_PASSES``, default 4), each
    of which forms at most one batch; after that it takes the unmodified path at
    its place in the queue. A pass that reaches the end of the queue with nothing
    admitted tries the passed-over requests again at once, unmodified, in queue
    order: with nothing else to run, waiting for the room is what the engine
    should do. Requests keep their queue order otherwise; only the oldest
    passed-over request's room is asked for, so the room is made in queue order.
  * Off, or on a cache without copy-ahead: no ``HostLoadDeferral`` exists and
    every hook is skipped.

Limits: the load's own host-to-device copy is still issued at admission and the
forward of that batch still waits for it; a load that is short only of draft
sidecar pages, a request without a host load whose allocation must evict (unless
the switch below is on), and a load on a budget this cannot read (see ``_room``)
are admitted as before.

Extend evictions (``SGLANG_TPU_PREFILL_DEFER_EXTEND_EVICTIONS=1``, off by default;
the same object, bound and counters). A request without a host load takes its
pages in ``prepare_for_extend``, once for the whole batch; a batch short of free
pages evicts there, and a victim without a host copy is waited for. So:
  * ``should_defer_extend`` (in ``add_one_req``, before the request is committed)
    passes a request over when the batch formed so far fits in free pages and
    would not with it. Pages the fence holds count: a forward's own allocation
    may take them. A batch that already has to evict takes the request as
    before: its one eviction makes the room in the same wait.
  * Its room is the oldest such request's (``extend_room_demand_tokens``):
    victims already copied and acknowledged are demoted at once by the
    free-ahead walk, and the request is then not passed over at all; the rest
    are copied at the end of the pass, and only if that pass formed a batch
    without it (a pass that admits nothing takes the request again at once,
    unmodified, and its own eviction then finds its victims unlocked, in order).
  * A request that would start a chunked prefill is not admitted ahead of a
    request passed over in the same pass: it would hold the one chunk slot for
    its whole prompt. It is passed over too, and counts its own passes.
  * Chunks ahead (``SGLANG_TPU_PREFILL_DEFER_EXTEND_AHEAD_CHUNKS``, default 4,
    0: off): a batch that leaves a request mid-prompt is followed by that
    request's next chunks, which ``add_chunked_req`` admits unconditionally, so
    nothing can be passed over. At the end of the pass the window is asked to
    cover the room of the next chunks (``extend_copy_demand_tokens``): their
    victims are copied, unwaited, while the forwards before them run, and stay
    on device until the chunk's own eviction demotes them. Nothing is freed
    ahead for chunks. When the batch just formed must itself evict, the copies
    are issued at the next HiCache poll, after its allocation, so that its
    eviction does not find its own victims locked under a copy in flight.
  * Not covered: a queued request this pass did not reach (its match, hence its
    need, is unknown); a batch short only of draft sidecar pages. The room is
    sized as one allocation of the tokens asked for, in each eviction order (Full
    leaves, and the SWA order when it has a window): an upper bound on what the
    evictions take, and copies only beyond the passed-over request's own room.
AROUND nothing: ``PrefillAdder.add_one_req``, ``Scheduler._get_new_batch_prefill_raw``
and the P/D prefill overlap loop call this directly, behind ``is not None``.
Upstream PR or issue: sgl-project/sglang-torchtpu#2843.
Remove when: core makes room for queued host loads off the admission path itself.
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any, Iterable, Iterator, Optional

from sglang_tpu.envs import envs as tpu_envs

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.managers.schedule_policy import PrefillAdder
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
    from sglang_tpu.hicache_write_back_copy_ahead import WriteBackCopyAhead

logger = logging.getLogger(__name__)

# Arbitrary; one line a minute, as the other cache-wait diag lines.
_STATS_LOG_INTERVAL_S = 60.0


class _Deferred:
    """A queued request that has been passed over and is not yet admitted."""

    __slots__ = ("passes", "batches", "expired", "extend")

    def __init__(self, *, extend: bool = False) -> None:
        # Passed over for its extend's eviction, not for a host load.
        self.extend = extend
        # Formation passes that passed it over; the starvation bound counts these.
        self.passes = 0
        # Batches formed (and so launched) since it was first passed over.
        self.batches = 0
        self.expired = False


class _Stats:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.passes = 0
        self.batches = 0
        # Requests passed over for the first time, and passes-over in all.
        self.requests = 0
        self.deferrals = 0
        # Requests admitted after being passed over; batches / passes they waited.
        self.admitted = 0
        self.admitted_batches = 0
        self.admitted_passes = 0
        self.max_batches = 0
        self.batches_while_pending = 0
        # The room was freed by demoting acked victims at once: not passed over.
        self.made_ready = 0
        # Loads that needed no room made.
        self.ready = 0
        self.retried = 0
        self.expired = 0
        self.left_queue = 0
        self.unsupported = 0
        # The same for requests passed over for their extend's eviction.
        self.extend_requests = 0
        self.extend_deferrals = 0
        self.extend_admitted = 0
        self.extend_ready = 0
        self.extend_made_ready = 0
        # Admitted into a batch that has to evict anyway.
        self.extend_joined = 0
        # Passed over so as not to start a chunked prefill ahead of an older
        # passed-over request.
        self.extend_held_back = 0
        # Passes that asked the window for the next chunks' room, and the tokens.
        self.ahead_passes = 0
        self.ahead_tokens = 0
        self.since = time.monotonic()


class HostLoadDeferral:
    """Passes over queued requests whose host load-back must first make room."""

    def __init__(
        self,
        *,
        cache: UnifiedRadixCache,
        copy_ahead: WriteBackCopyAhead,
        max_passes: int,
        defer_loads: bool = True,
        defer_extends: bool = False,
        ahead_chunks: int = 0,
    ) -> None:
        self._cache = cache
        self._copy_ahead = copy_ahead
        self.max_passes = max(0, int(max_passes))
        # SGLANG_TPU_PREFILL_DEFER_HOST_LOADS / _DEFER_EXTEND_EVICTIONS.
        self.defer_loads = defer_loads
        self.defer_extends = defer_extends
        # Chunks of a request left mid-prompt whose room is copied ahead.
        self.ahead_chunks = max(0, int(ahead_chunks)) if defer_extends else 0
        # The request whose extend room is asked for in this pass, and the
        # tokens its own allocation makes room for.
        self._room_req: Optional[Req] = None
        self._room_tokens = 0
        # rid -> state of every request passed over and still queued.
        self._pending: dict[str, _Deferred] = {}
        # Requests passed over in the current pass, in queue order.
        self._pass_deferred: list[Req] = []
        # The request add_one_req just passed over, until the scheduler takes it.
        self._last_deferred: Optional[Req] = None
        # True in the tail of a pass that admitted nothing: no more passing over.
        self._retrying = False
        self._warned_unsupported = False
        self.stats = _Stats()

    # ----- the formation pass ---------------------------------------------------

    def begin_pass(self) -> None:
        """Start of ``_get_new_batch_prefill_raw``. The room asked for in the last
        pass has served the HiCache poll that ran since; a request passed over
        again in this pass asks again, so a request that left the queue, or that
        the pass no longer reaches, keeps no reserve."""
        self._pass_deferred.clear()
        self._last_deferred = None
        self._retrying = False
        self._room_req = None
        self._room_tokens = 0
        copy_ahead = self._copy_ahead
        copy_ahead.room_demand_tokens = 0
        copy_ahead.extend_room_demand_tokens = 0
        copy_ahead.extend_copy_demand_tokens = 0
        self.stats.passes += 1

    def should_defer_load(
        self,
        adder: PrefillAdder,
        req: Req,
        *,
        load_budget: dict,
        host_load_tokens: int,
    ) -> bool:
        """Whether ``req``, about to prepare its host load-back with
        ``load_budget``, is passed over in this pass. Called with the request's
        device prefix and its host match locked, as ``prepare_load_back`` is."""
        if not self.defer_loads or not self._may_pass_over(adder, req):
            return False
        entry = self._pending.get(req.rid)
        room = self._room(adder, load_budget, host_load_tokens)
        if room is None:
            self.stats.unsupported += 1
            return False
        target, ready = room
        if ready:
            if entry is None:
                self.stats.ready += 1
            return False
        copy_ahead = self._copy_ahead
        if copy_ahead.room_demand_tokens == 0 and self._room_req is None:
            # The oldest request passed over in this pass: start its room now.
            # Victims already copied and acknowledged leave at once; the rest are
            # copied without waiting and leave at a later HiCache poll.
            copy_ahead.room_demand_tokens = target
            copy_ahead.free_ahead()
            copy_ahead.refill()
            self._cache.flush_pending_backups()
            _, ready = self._room(adder, load_budget, host_load_tokens)
            if ready:
                self.stats.made_ready += 1
                return False
        if entry is None:
            entry = self._pending[req.rid] = _Deferred()
            self.stats.requests += 1
        entry.passes += 1
        self.stats.deferrals += 1
        self._pass_deferred.append(req)
        self._last_deferred = req
        return True

    def should_defer_extend(
        self,
        adder: PrefillAdder,
        req: Req,
        *,
        extend_len: int,
        is_chunked: bool,
    ) -> bool:
        """Whether ``req``, selected for an extend of ``extend_len`` tokens with no
        host load, is passed over in this pass. Called before the request is
        committed, with its device prefix locked."""
        if not self.defer_extends or not self._may_pass_over(adder, req):
            return False
        stats = self.stats
        entry = self._pending.get(req.rid)
        page_size = adder.page_size
        # What prepare_for_extend makes room for: the batch's new tokens and a
        # page for each of its requests (StaticKVStorage.take_extend; sharded
        # pools, which take more, are never passed over: _may_pass_over).
        batch_tokens = sum(
            r.extend_end - r.prefix_len + page_size for r in adder.can_run_list
        )
        total = batch_tokens + max(0, int(extend_len)) + page_size
        target, ready = self._extend_room(total)
        if ready or (batch_tokens and not self._extend_room(batch_tokens)[1]):
            if is_chunked and self._pass_deferred:
                # It would hold the chunk slot, for its whole prompt, ahead of
                # an older request passed over in this pass.
                stats.extend_held_back += 1
                return self._pass_over_extend(req, entry)
            if entry is None:
                if ready:
                    stats.extend_ready += 1
                else:
                    # The batch has to evict for the requests it already holds:
                    # that eviction makes this request's room in the same wait.
                    stats.extend_joined += 1
            return False
        copy_ahead = self._copy_ahead
        if not self._pass_deferred:
            # The oldest request passed over in this pass. Victims already copied
            # and acknowledged leave now, as its own eviction would have them;
            # the copies of the rest are issued at the end of the pass.
            copy_ahead.extend_room_demand_tokens = target
            copy_ahead.free_ahead()
            if self._extend_room(total)[1]:
                copy_ahead.extend_room_demand_tokens = 0
                stats.extend_made_ready += 1
                return False
            self._room_req = req
            self._room_tokens = total - batch_tokens
        return self._pass_over_extend(req, entry)

    def _may_pass_over(self, adder: PrefillAdder, req: Req) -> bool:
        """Whether ``req`` may still be passed over in this pass at all."""
        if (
            self._retrying
            # Both have already recorded this candidate (sharded scratch pages,
            # the delayer's negotiation): admission must go through.
            or adder.kv_shard_scratch_spec is not None
            or adder.prefill_delayer_single_pass is not None
        ):
            return False
        entry = self._pending.get(req.rid)
        if entry is not None and entry.passes >= self.max_passes:
            if not entry.expired:
                entry.expired = True
                self.stats.expired += 1
            return False
        return entry is not None or self.max_passes > 0

    def _pass_over_extend(self, req: Req, entry: Optional[_Deferred]) -> bool:
        if entry is None:
            entry = self._pending[req.rid] = _Deferred(extend=True)
            self.stats.extend_requests += 1
        entry.passes += 1
        self.stats.extend_deferrals += 1
        self._pass_deferred.append(req)
        self._last_deferred = req
        return True

    def take_deferred(self, req: Req) -> bool:
        """Whether the ``add_one_req`` call that just returned passed ``req`` over."""
        if self._last_deferred is not req:
            return False
        self._last_deferred = None
        return True

    def with_retry(self, candidates: Iterable[Req], adder: PrefillAdder) -> Iterator:
        """``candidates``, then, if the pass reached their end with nothing
        admitted, the requests it passed over, which then take the unmodified
        path: nothing else can run, so their wait holds nobody back."""
        yield from candidates
        if adder.can_run_list or not self._pass_deferred:
            return
        self._retrying = True
        self.stats.retried += 1
        yield from list(self._pass_deferred)

    def end_pass(self, can_run_list: list, waiting_queue: Iterable[Req]) -> None:
        """End of the admission loop: ``can_run_list`` is the pass's batch (empty:
        none is formed) and ``waiting_queue`` still holds its requests."""
        stats = self.stats
        formed = bool(can_run_list)
        if formed:
            stats.batches += 1
        if self._pending:
            for req in can_run_list:
                entry = self._pending.pop(req.rid, None)
                if entry is None:
                    continue
                stats.admitted += 1
                stats.extend_admitted += entry.extend
                stats.admitted_batches += entry.batches
                stats.admitted_passes += entry.passes
                stats.max_batches = max(stats.max_batches, entry.batches)
        if self._pending:
            queued = {req.rid for req in waiting_queue}
            for rid in [rid for rid in self._pending if rid not in queued]:
                # Aborted, or taken out of the queue by something else.
                del self._pending[rid]
                stats.left_queue += 1
        if formed and self._pending:
            stats.batches_while_pending += 1
            for entry in self._pending.values():
                entry.batches += 1
        if self.defer_extends:
            self._ask_extend_room(can_run_list)
        self._maybe_log()

    def _ask_extend_room(self, can_run_list: list) -> None:
        """End of a pass: the room of the request passed over for its extend, and
        of the next chunks of a request the batch leaves mid-prompt, asked of the
        copy-ahead window (and, for the request, of the free-ahead walk) until
        the next pass starts."""
        copy_ahead = self._copy_ahead
        page_size = self._cache.page_size
        own = 0
        if self._room_req is not None and not any(
            req is self._room_req for req in can_run_list
        ):
            own = self._room_tokens
        ahead = 0
        batch_tokens = 0
        for req in can_run_list:
            chunk = req.extend_end - req.prefix_len
            batch_tokens += chunk + page_size
            left = len(req.full_untruncated_fill_ids) - req.extend_end
            if left > 0 and chunk > 0 and self.ahead_chunks > 0:
                # Its next chunks are of this size at most, a page each on top.
                chunks = min(self.ahead_chunks, -(-left // chunk))
                ahead += min(left, chunks * chunk) + chunks * page_size
        room = self._extend_room(own)[0] if own else 0
        copy_ahead.extend_room_demand_tokens = room
        copy_ahead.extend_copy_demand_tokens = 0
        if not (own or ahead):
            return
        if ahead:
            self.stats.ahead_passes += 1
            self.stats.ahead_tokens += ahead
        if not batch_tokens or self._extend_room(batch_tokens)[1]:
            # No eviction follows this pass, so no victim it would take is put
            # under a copy's lock: issue the copies now, counting the pages the
            # batch is about to take.
            copy_ahead.extend_copy_demand_tokens = (
                self._extend_room(own + ahead + batch_tokens)[0] - room
            )
            copy_ahead.refill()
            self._cache.flush_pending_backups()
        # What the next HiCache poll reads, the batch's pages taken by then.
        copy_ahead.extend_copy_demand_tokens = self._extend_room(own + ahead)[0] - room

    # ----- reads ----------------------------------------------------------------

    @property
    def num_pending(self) -> int:
        return len(self._pending)

    def _room(
        self, adder: PrefillAdder, load_budget: dict, host_load_tokens: int
    ) -> Optional[tuple[int, bool]]:
        """(Full-KV tokens the load needs free on device, whether it would run now
        without evicting and without waiting for a forward), or None when this
        budget's reclaim cannot be read."""
        budget = adder.memory_budget
        probe = getattr(budget, "load_back_room", None)
        if probe is not None:
            # The TPU unified pool: the budget's own demand against its page store.
            return probe(host_load_tokens=host_load_tokens, **load_budget)
        from sglang.srt.mem_cache.prefill_budget import PrefillBudget

        if type(budget).prepare_load_back is not PrefillBudget.prepare_load_back:
            # A budget that reclaims in prepare_load_back by rules not read here.
            if not self._warned_unsupported:
                self._warned_unsupported = True
                logger.warning(
                    "Prefill host-load deferral: %s reclaims for a load-back in a "
                    "way this does not read; its loads are admitted as before.",
                    type(budget).__name__,
                )
            return None
        # Pools of their own, no reclaim before the load: the load evicts when the
        # token pool cannot serve its tokens (owner_rows_ready), and its allocation
        # waits for a forward when the pages not held by the fence are short.
        page_size = adder.page_size
        target = -(-max(0, int(host_load_tokens)) // page_size) * page_size
        return target, self._copy_ahead.free_device_tokens() >= target

    def _extend_room(self, num_tokens: int) -> tuple[int, bool]:
        """(Full-KV tokens an extend allocation that makes room for ``num_tokens``
        needs free on device, whether it would evict nothing). Pages the fence
        holds count as free: a forward's own allocation may take them."""
        allocator = self._cache.token_to_kv_pool_allocator
        probe = getattr(allocator, "extend_room", None)
        if probe is not None:
            # The TPU unified pool: shared page ids, Full and window.
            return probe(num_tokens)
        # Pools of their own: the token pool's shortfall is what evicts Full KV
        # (a window pool's shortfall is not read: such a batch evicts as before).
        page_size = self._cache.page_size
        target = -(-max(0, int(num_tokens)) // page_size) * page_size
        copy_ahead = self._copy_ahead
        available = copy_ahead.free_device_tokens() + copy_ahead.held_device_tokens()
        return target, available >= target

    # ----- log ------------------------------------------------------------------

    def _maybe_log(self) -> None:
        # A rank-local clock, for the log line only.
        stats = self.stats
        now = time.monotonic()
        span = now - stats.since
        if span < _STATS_LOG_INTERVAL_S:
            return
        from sglang_tpu import cache_wait_diag

        if cache_wait_diag.logs_on_this_rank():
            logger.info(
                "Prefill defer diag over %.0fs: passes %d, batches %d; requests "
                "deferred %d in %d deferrals; admitted after deferral %d, waited "
                "%d batches / %d passes in all, at most %d batches; batches "
                "launched with a deferred request pending %d; host loads with "
                "room free %d, with room freed at once %d; retried with nothing "
                "else to run %d, reached the bound of %d passes %d, left the "
                "queue %d, budget not read %d; extends: requests deferred %d in "
                "%d deferrals, admitted after deferral %d, room free %d, freed "
                "at once %d, admitted into a batch that evicts anyway %d, held "
                "behind a deferred request %d, next chunks' room asked on %d "
                "passes for %d tokens; pending now %d",
                span,
                stats.passes,
                stats.batches,
                stats.requests,
                stats.deferrals,
                stats.admitted,
                stats.admitted_batches,
                stats.admitted_passes,
                stats.max_batches,
                stats.batches_while_pending,
                stats.ready,
                stats.made_ready,
                stats.retried,
                self.max_passes,
                stats.expired,
                stats.left_queue,
                stats.unsupported,
                stats.extend_requests,
                stats.extend_deferrals,
                stats.extend_admitted,
                stats.extend_ready,
                stats.extend_made_ready,
                stats.extend_joined,
                stats.extend_held_back,
                stats.ahead_passes,
                stats.ahead_tokens,
                len(self._pending),
            )
        stats.reset()


def deferral_unsupported_reason(scheduler: Any) -> Optional[str]:
    """Why ``scheduler``'s engine cannot defer host loads, or None."""
    from sglang.srt.disaggregation.mode import DisaggregationMode

    if scheduler.disaggregation_mode != DisaggregationMode.PREFILL:
        return "it is for P/D prefill engines"
    cache = scheduler.tree_cache
    if getattr(cache, "_write_back_copy_ahead", None) is None:
        return "it needs the TPU DMA write_back copy-ahead cache"
    if cache.buffer_pipeline is not None or cache.linker is not None:
        return "it does not support the buffer-mode host pipeline or a linker"
    if getattr(cache.token_to_kv_pool_allocator, "kv_free_fence", None) is None:
        # The fence is what tells pages a running forward may still write from
        # free ones; the room test reads its held pages.
        return "it needs the KV free fence"
    return None


def attach_host_load_deferral(scheduler: Any) -> Optional[HostLoadDeferral]:
    """The deferral of ``scheduler``'s P/D prefill loop when the switch is on and
    the engine supports it, else None. The switches (host loads, extend evictions)
    are read first: with both off the scheduler is not touched."""
    defer_loads = bool(tpu_envs.SGLANG_TPU_PREFILL_DEFER_HOST_LOADS.get())
    defer_extends = bool(tpu_envs.SGLANG_TPU_PREFILL_DEFER_EXTEND_EVICTIONS.get())
    if not (defer_loads or defer_extends):
        return None
    reason = deferral_unsupported_reason(scheduler)
    if reason is not None:
        logger.warning("Prefill host-load and extend deferral is off: %s.", reason)
        return None
    cache = scheduler.tree_cache
    max_passes = tpu_envs.SGLANG_TPU_PREFILL_DEFER_HOST_LOADS_MAX_PASSES.get()
    ahead_chunks = tpu_envs.SGLANG_TPU_PREFILL_DEFER_EXTEND_AHEAD_CHUNKS.get()
    deferral = HostLoadDeferral(
        cache=cache,
        copy_ahead=cache._write_back_copy_ahead,
        max_passes=4 if max_passes is None else max_passes,
        defer_loads=defer_loads,
        defer_extends=defer_extends,
        ahead_chunks=0 if ahead_chunks is None else ahead_chunks,
    )
    if defer_loads:
        logger.info(
            "Prefill host-load deferral: a queued request whose host load-back "
            "must first make room is passed over for at most %d formation passes.",
            deferral.max_passes,
        )
    if defer_extends:
        logger.info(
            "Prefill extend deferral: a queued request whose new tokens would "
            "make the batch evict is passed over for at most %d formation "
            "passes; the room of the next %d chunks of a request left "
            "mid-prompt is copied ahead.",
            deferral.max_passes,
            deferral.ahead_chunks,
        )
    return deferral
