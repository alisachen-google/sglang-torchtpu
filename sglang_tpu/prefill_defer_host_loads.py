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
How: always on a P/D prefill (overlap loop) whose cache's write policy is
     write_back and has the TPU copy-ahead window; there is no switch, and under
     write_through or any other policy, and on every other engine, no
     ``HostLoadDeferral`` exists. In ``PrefillAdder.add_one_req``,
     just before the budget's ``prepare_load_back``, ``HostLoadDeferral
     .should_defer_load`` asks, from counts only, whether the load would run now
     without evicting and without waiting for a forward. If not, the request is
     passed over (the scheduler's admission loop goes on to the next candidate
     instead of ending the pass) and its room is asked of the copy-ahead window
     (``WriteBackCopyAhead.room_demand_tokens``): the victims its own eviction
     would have taken are copied now without waiting, and the free-ahead walk
     demotes them at the HiCache poll once their copies carry the acknowledgement
     of every rank. A later pass finds the room free and admits the request by the
     unmodified path. Nothing of the request is loaded or reserved on device, and
     nothing of it is made visible, while it is passed over; only its matched
     prefix is pinned in the host tier (see the rules).

Rules (the reasons are next to each check):
  * Page safety is that of the paths used, none of which is changed: a victim
    leaves the device only in ``WriteBackCopyAhead.free_ahead`` (host copy
    complete, acknowledged on every rank, unlocked, out of every running
    forward's reach), a copy is issued by ``refill`` under the node lock it holds
    until the ack, and the load itself, its copy targets and the forward that
    waits for it are the unmodified admission of a later pass.
  * Every decision reads state every rank shares: the waiting queue and its
    order, the tree, the allocators' and host pools' free and held page counts
    (held pages change only when a forward is formed or its result processed),
    the counters kept here, the window copies in flight (counted at issue,
    forgotten at the reduced ack), and, through ``free_ahead``, acks reaped from
    the MIN-reduced count. No clock and no local event enters a decision; the
    clock is for the log line.
  * No starvation. The bound is on batches: a request is passed over only while
    fewer than ``max_batches`` batches
    (``SGLANG_TPU_PREFILL_DEFER_HOST_LOADS_MAX_BATCHES``, default 4) have been
    launched since it was first passed over, whether or not the passes that
    formed them reached it (a pass that only continues a chunked prefill, or
    that ends before its place in the queue, launches a batch all the same).
    After that every pass that reaches it gives it the unmodified path at its
    place in the queue. A bound of 0 passes nobody over at all: admission is the
    unmodified one. A pass that forms no batch does not leave it passed
    over either: one that reaches the end of the queue with nothing admitted
    tries the passed-over requests again at once, unmodified, in queue order
    (with nothing else to run, waiting for the room is what the engine should
    do), and one that ends earlier is followed by a pass that passes nobody
    over. Requests keep their queue order otherwise; only the oldest
    passed-over request's room is asked for, so the room is made in queue order.
    A request that would start a chunked prefill is not admitted ahead of a
    request passed over in the same pass: it would hold the one chunk slot, for
    its whole prompt, in passes that never reach the older request.
  * What a passed-over request waits for is kept. Its matched prefix is
    host-locked, every node of the path and every component (so its window
    slice too), by the lock the load path and the offload to decode DRAM use
    (``lock_host_path``), from the pass that first passes it over until the end
    of the pass that admits it, by which time the load holds its own locks; or
    until the start or end of the first pass that no longer finds it in the
    waiting queue (aborted, or taken out by something else); or until the cache
    is reset. A host lock holds host pages only: nothing of the request is on
    device, and its device prefix, if any, is evicted as before. Every rank
    takes and releases the pins in the same passes.
  * The room does not push out what queued requests need. The copies the room
    demand adds (victims past the standing copy-ahead window) are issued only
    into free host room (``WriteBackCopyAhead.demand_spares_host``): they evict
    nothing from the host tier, so not the prefix of a queued request either,
    whether or not a pass has matched it yet. When the host tier cannot take
    them that way the request is not passed over: it takes the unmodified path
    in this pass. ``SGLANG_TPU_PREFILL_DEFER_ROOM_EVICTS_HOST=1`` lifts this
    (the room's copies then evict from the host tier as an eviction's would;
    pinned prefixes are still safe, prefixes of requests no pass has matched are
    not).
  * Pins cannot wedge the host tier. When the host tier is stuck (a window copy
    found no host room even after evicting all it may, or no host leaf is
    evictable and no page is free) every pin is released at the start of the
    pass and that pass passes nobody over: the unmodified path, not a wait.
  * No new room while the copy channel is busy. A request that would be the one
    to ask for room is not passed over for the first time while the window has
    more copies in flight than its standing size allows, that is, while an
    earlier demand's copies have not been acknowledged: its room's copies would
    queue behind them and its load behind both.
    ``SGLANG_TPU_PREFILL_DEFER_BUSY_COPY_TOKENS`` sets the threshold (0: off).
  * Write_back only. Not a P/D prefill, or a write policy other than
    write_back: no ``HostLoadDeferral`` exists, every hook is skipped and
    nothing is logged. A write_back prefill without a precondition
    (``deferral_unsupported_reason``: the copy-ahead window, no buffer-mode
    pipeline or linker, the KV free fence) says so once at startup and gets none
    either. A policy changed while the engine runs (a storage backend attached
    with another one) stops it: a pass that finds the cache no longer
    write_back passes nobody over.

Early loads (on with the deferral wherever ``early_load_unsupported_reason``
finds nothing, else off with one startup line; see
``prefill_defer_load_early``). The pass that finds the room of a passed-over
request free does not admit it: it issues the load's host-to-device copy at once,
into pages no tree node and no request names, and passes the request over again
(it asks for no room now, so the next request's room is made). ``begin_pass``
polls the copies; one that is done on every rank is committed as the request's
device prefix, and the pass admits the request by the unmodified path with
nothing to load. The bound is unchanged: a request whose bound is reached, or
that a pass may not pass over, is admitted in that pass, the copy waited for at
its start (where the unmodified path would have waited for the same copy in the
forward). A request that leaves the queue leaves the load to be released at its
ack.

Limits: without early loads the load's own host-to-device copy is issued at
admission and the forward of that batch waits for it; an early load is issued
only for a request that was passed over, not for a load whose room is free at
first sight; the host prefix of a queued request
that was never passed over is not pinned (the room's copies spare it, other host
evictions take it as before); a load that is short only of draft
sidecar pages and a load on a budget this cannot read (see ``_room``) are
admitted as before.

Extend evictions (on with the deferral; the same object, bound and counters). A
request without a host load takes its pages in ``prepare_for_extend``, once for
the whole batch; a batch short of free pages evicts there, and a victim without a
host copy is waited for. So:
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
    its whole prompt. It is passed over too, under its own bound.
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
Allocation reserve (``SGLANG_TPU_HICACHE_RESERVE_AHEAD_BATCHES``, default 4 batches,
0: none; on with the deferral). Deferral cannot help the batch every pass must
form: the next chunk of a prompt in prefill, or the only request there is. Its
allocation evicted on the spot, and a victim backed up there is read behind the
running forward, so the batch was launched only after that forward. ``end_pass``
tells the copy-ahead window each batch's new tokens (``note_batch``) and the
window keeps the pools an eviction was asked for that many batches free: the
victims are copied without a wait and leave at the HiCache poll once every rank
acknowledged the copy (``WriteBackCopyAhead``, allocation reserve), so the
allocation takes free pages. A reserve that runs dry leaves the eviction as it was.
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
from sglang_tpu.prefill_defer_load_early import PENDING as EARLY_PENDING

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.managers.schedule_policy import PrefillAdder
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
    from sglang_tpu.hicache_write_back_copy_ahead import WriteBackCopyAhead
    from sglang_tpu.prefill_defer_load_early import EarlyHostLoads, EarlyLoad

logger = logging.getLogger(__name__)

# Arbitrary; one line a minute, as the other cache-wait diag lines.
_STATS_LOG_INTERVAL_S = 60.0


class _Deferred:
    """A queued request that has been passed over and is not yet admitted."""

    __slots__ = (
        "passes",
        "batches",
        "expired",
        "extend",
        "matched_tokens",
        "lost",
        "pin_node",
        "pins",
        "pin_dropped",
        "early",
        "early_tried",
    )

    def __init__(self, *, extend: bool = False, matched_tokens: int = 0) -> None:
        # Passed over for its extend's eviction, not for a host load.
        self.extend = extend
        # Formation passes that passed it over.
        self.passes = 0
        # Batches formed (and so launched) since it was first passed over; the
        # starvation bound counts these.
        self.batches = 0
        self.expired = False
        # Cached tokens (device prefix and host hit) its match found when it was
        # first passed over for its host load, and whether a later match found
        # fewer.
        self.matched_tokens = matched_tokens
        self.lost = False
        # The matched node whose path is host-locked, and the locks
        # (``unlock_host_path`` takes them); None: nothing is pinned.
        self.pin_node: Optional[int] = None
        self.pins: Optional[list] = None
        # Its pin was let go while it was still queued (host tier stuck, cache
        # reset): from then on it is a queued request like any other.
        self.pin_dropped = False
        # Its early load (``prefill_defer_load_early.EarlyLoad``), and whether
        # one was ever issued for it: at most one a request.
        self.early: Optional[EarlyLoad] = None
        self.early_tried = False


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
        # Host prefixes pinned and unpinned (a request whose match moved is
        # pinned again), and passes that dropped every pin with the host stuck.
        self.pins_taken = 0
        self.pins_released = 0
        self.pins_dropped_stuck = 0
        # Not passed over: the host tier could not take the room's copies
        # without evicting; the window had an earlier demand's copies in flight.
        self.refused_host = 0
        self.refused_busy = 0
        # Requests whose later match found fewer cached tokens than the match
        # they were first passed over with: under their pin (must stay 0), and
        # after their pin was dropped with the host tier stuck or the cache reset.
        self.lost_prefix = 0
        self.lost_unpinned = 0
        # Host loads passed over so as not to start a chunked prefill ahead of
        # an older passed-over request.
        self.held_back = 0
        # Early loads. Issued, and the
        # Full-KV tokens; issued with more window copies in flight than the busy
        # threshold; not issued: the copy targets were not free, or the load is
        # one this does not issue (below the load threshold, a pool it does not
        # size, a foreign load's pin).
        self.early_issued = 0
        self.early_issued_tokens = 0
        self.early_issued_busy = 0
        self.early_no_room = 0
        self.early_declined = 0
        # Passes-over of a request whose copy was in flight.
        self.early_deferrals = 0
        # Acknowledged on every rank and committed while the request was still
        # passed over, and the tokens; of the copies finished, those waited for
        # (bound reached, a pass that passes nobody over, nothing else to run,
        # a cache reset).
        self.early_acked = 0
        self.early_acked_tokens = 0
        self.early_waits = 0
        # Requests admitted with their early prefix on device; admitted while
        # their copy was still in flight (by a path that could not pass them
        # over: they loaded again, unmodified; expected 0).
        self.early_admitted = 0
        self.early_admitted_pending = 0
        # Loads whose pages went back to the allocator uncommitted (after the
        # ack), and committed prefixes whose request left the queue.
        self.early_released = 0
        self.early_left_cached = 0
        # Batches by what their allocations (host loads and the extend) did:
        # evicted for room, and of those waited for a device-to-host copy; the
        # rest were served from free room.
        self.room_batches = 0
        self.room_evicted = 0
        self.room_waited = 0
        # The allocation reserve as each batch found it, before its own extend
        # allocation: tokens available in the Full and the window pool, summed
        # and the lowest; the targets as of the last batch.
        self.reserve_samples = 0
        self.reserve_full_sum = 0
        self.reserve_window_sum = 0
        self.reserve_full_min: Optional[int] = None
        self.reserve_window_min: Optional[int] = None
        self.reserve_full_target = 0
        self.reserve_window_target = 0
        # Continuing chunks that chunk sharing capped for waiting requests;
        # those no waiting request joined, and of them the passes a refusal for
        # memory ended; the chunks that took the cap back, and the tokens.
        self.chunk_caps = 0
        self.chunk_caps_unused = 0
        self.chunk_caps_memory_refusal = 0
        self.chunk_caps_returned = 0
        self.chunk_cap_tokens_returned = 0
        self.since = time.monotonic()


class HostLoadDeferral:
    """Passes over queued requests whose host load-back must first make room."""

    def __init__(
        self,
        *,
        cache: UnifiedRadixCache,
        copy_ahead: WriteBackCopyAhead,
        max_batches: int,
        defer_loads: bool = True,
        defer_extends: bool = False,
        ahead_chunks: int = 0,
        room_evicts_host: bool = False,
        busy_copy_tokens: Optional[int] = None,
        load_early: bool = False,
    ) -> None:
        self.stats = _Stats()
        self._cache = cache
        self._copy_ahead = copy_ahead
        # Batches launched while a request is passed over, at most.
        self.max_batches = max(0, int(max_batches))
        # Whether the room's copies may evict from the host tier
        # (SGLANG_TPU_PREFILL_DEFER_ROOM_EVICTS_HOST); the window is told.
        self.room_evicts_host = room_evicts_host
        copy_ahead.demand_spares_host = not room_evicts_host
        # Window copies in flight above which no new room is asked for; None:
        # the window's standing size; 0: never refused.
        self.busy_copy_tokens = busy_copy_tokens
        self._copies_busy = False
        # ``WriteBackCopyAhead.num_host_full`` as of the last pass.
        self._seen_host_full = copy_ahead.num_host_full
        # Which of the two deferrals this object makes. An engine's deferral
        # (``attach_host_load_deferral``) makes both.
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
        # True when this pass passes nobody over (any more): the tail of a pass
        # that admitted nothing, the pass after one that formed no batch and
        # could not try its passed-over requests again, a pass that found the
        # host tier stuck.
        self._no_pass_over = False
        self._no_pass_over_next = False
        self._warned_unsupported = False
        # Early loads: the loads of passed-over requests issued before their
        # admission; None: off.
        self._early: Optional[EarlyHostLoads] = None
        if load_early and defer_loads:
            from sglang_tpu.prefill_defer_load_early import EarlyHostLoads

            self._early = EarlyHostLoads(
                cache=cache, copy_ahead=copy_ahead, stats=self.stats
            )
        # Window copies in flight above which the channel counts as busy, as of
        # this pass, and whether the room test of the load just asked about
        # found its room free.
        self._busy_threshold = 0
        self._room_ready = False
        # Whether that room test asked the window for the load's room.
        self._room_asked = False
        # Whether the last pass formed a batch whose evictions are not counted yet.
        self._batch_formed = False
        # The copy-ahead counters as of the last log line.
        self._seen_reserve = (0, 0, 0, 0, 0, 0)
        self._seen_reserve_poll_ends = dict(copy_ahead.reserve_poll_ends)

    # ----- the formation pass ---------------------------------------------------

    def begin_pass(self, waiting_queue: Optional[Iterable[Req]] = None) -> None:
        """Start of ``_get_new_batch_prefill_raw``, which runs it on every pass,
        also one that returns before the admission loop; ``waiting_queue`` is the
        queue as the pass finds it. The room asked for in the last pass has
        served the HiCache poll that ran since; a request passed over again in
        this pass asks again, so a request that left the queue, or that the pass
        no longer reaches, keeps no reserve; one that left the queue keeps no
        pin either."""
        self._pass_deferred.clear()
        self._last_deferred = None
        # The evictions since the last pass began are those of the batch it
        # formed: its host loads (before ``end_pass``) and its extend (after).
        evictions, waited = self._copy_ahead.take_eviction_marks()
        if self._batch_formed:
            self._batch_formed = False
            self.stats.room_batches += 1
            self.stats.room_evicted += evictions > 0
            self.stats.room_waited += waited > 0
        # Kept until a pass reaches ``end_pass``: a pass that returns before the
        # admission loop does not use it up.
        # Write_back only: a policy changed while the engine runs (a storage
        # backend attached with another one, on every rank alike) leaves the
        # unmodified path.
        self._no_pass_over = self._no_pass_over_next or not self._cache.is_write_back
        self._room_req = None
        self._room_tokens = 0
        copy_ahead = self._copy_ahead
        copy_ahead.room_demand_tokens = 0
        copy_ahead.extend_room_demand_tokens = 0
        copy_ahead.extend_copy_demand_tokens = 0
        self.stats.passes += 1
        if waiting_queue is not None:
            self._forget_departed(waiting_queue)
        if self._host_tier_stuck():
            # Pins must not be what keeps the host tier from making room: let
            # go of all of them and take the unmodified path in this pass.
            self._no_pass_over = True
            if self.release_all_pins():
                self.stats.pins_dropped_stuck += 1
        threshold = self.busy_copy_tokens
        if threshold is None:
            threshold = copy_ahead.standing_window_tokens()
        self._busy_threshold = threshold
        self._copies_busy = (
            threshold > 0 and copy_ahead.inflight_copy_tokens() > threshold
        )
        early = self._early
        if early is not None:
            # Before any match of this pass: a copy done on every rank becomes
            # its request's device prefix (or, its request gone, free pages).
            early.poll()
            # A request this pass may not pass over is admitted in it: the copy
            # the unmodified path would wait for in the forward is waited for
            # here, and the request then has nothing to load.
            early.settle(
                entry.early
                for entry in self._pending.values()
                if entry.early is not None
                and (self._no_pass_over or entry.batches >= self.max_batches)
            )

    def should_defer_load(
        self,
        adder: PrefillAdder,
        req: Req,
        *,
        load_budget: dict,
        host_load_tokens: int,
        is_chunked: bool = False,
    ) -> bool:
        """Whether ``req``, about to prepare its host load-back with
        ``load_budget``, is passed over in this pass. Called with the request's
        device prefix and its host match locked, as ``prepare_load_back`` is;
        ``is_chunked``: its admission would start a chunked prefill."""
        if not self.defer_loads:
            return False
        entry = self._pending.get(req.rid)
        self._note_match(req, entry)
        if not self._may_pass_over(adder, req):
            return False
        if self._early_in_flight(entry):
            # Its copy is in flight: it waits for the ack and asks for no room,
            # so the next request's room is the one being made.
            self.stats.early_deferrals += 1
        elif not self._load_waits_for_room(
            adder, req, entry, load_budget, host_load_tokens
        ):
            if self._room_ready and self._issue_early(req, entry):
                # Its room is free: the copy runs under the forwards of the
                # requests behind it, and it is admitted once the copy landed.
                pass
            elif not (is_chunked and self._pass_deferred):
                return False
            else:
                # It would hold the chunk slot, for its whole prompt, ahead of
                # an older request passed over in this pass.
                self.stats.held_back += 1
        if entry is None:
            entry = self._pending[req.rid] = _Deferred(
                matched_tokens=_matched_tokens(req)
            )
            self.stats.requests += 1
        # Before anything else can run: the host prefix it waits for stays.
        self._pin(req, entry)
        entry.passes += 1
        self.stats.deferrals += 1
        self._pass_deferred.append(req)
        self._last_deferred = req
        return True

    def _load_waits_for_room(
        self,
        adder: PrefillAdder,
        req: Req,
        entry: Optional[_Deferred],
        load_budget: dict,
        host_load_tokens: int,
    ) -> bool:
        """Whether the load must first make room and that room is to be made off
        the admission path; asks for the room when ``req`` is the oldest such
        request of the pass. False: the load takes the unmodified path now."""
        self._room_ready = False
        self._room_asked = False
        room = self._room(adder, load_budget, host_load_tokens)
        if room is None:
            self.stats.unsupported += 1
            return False
        target, ready = room
        if ready:
            self._room_ready = True
            if entry is None:
                self.stats.ready += 1
            return False
        copy_ahead = self._copy_ahead
        if copy_ahead.room_demand_tokens != 0 or self._room_req is not None:
            # An older request's room is being made; this one's comes after.
            return True
        if entry is None and not self._pass_deferred and self._copies_busy:
            # It would be the one to ask for room, behind an earlier demand's
            # copies: see the module docstring.
            self.stats.refused_busy += 1
            return False
        # The oldest request passed over in this pass: start its room now.
        # Victims already copied and acknowledged leave at once; the rest are
        # copied without waiting and leave at a later HiCache poll.
        copy_ahead.room_demand_tokens = target
        if self._host_cannot_take_room():
            copy_ahead.room_demand_tokens = 0
            self.stats.refused_host += 1
            return False
        self._room_asked = True
        copy_ahead.free_ahead()
        copy_ahead.refill()
        self._cache.flush_pending_backups()
        _, ready = self._room(adder, load_budget, host_load_tokens)
        if ready:
            self._room_ready = True
            self.stats.made_ready += 1
            return False
        return True

    # ----- early loads ----------------------------------------------------------

    @staticmethod
    def _early_in_flight(entry: Optional[_Deferred]) -> bool:
        """Whether ``entry`` has an early load whose copy is not yet finished."""
        return (
            entry is not None
            and entry.early is not None
            and entry.early.state == EARLY_PENDING
        )

    def _issue_early(self, req: Req, entry: Optional[_Deferred]) -> bool:
        """Issue the host load of ``req``, whose room is free, now instead of at
        its admission; True: it is passed over until the copy is acknowledged.
        Only for a request that was passed over before, once."""
        early = self._early
        if early is None or entry is None or entry.early_tried:
            return False
        node_id = getattr(req, "best_match_node", None)
        if node_id is None:
            return False
        # Before any copy this pass may add for another request's room: of the
        # copies this pass issues, the load is the first on the channel.
        busy = (
            self._busy_threshold > 0
            and self._copy_ahead.inflight_copy_tokens() > self._busy_threshold
        )
        load = early.issue(node_id)
        if load is None:
            return False
        entry.early = load
        entry.early_tried = True
        self.stats.early_issued_busy += busy
        if self._room_asked:
            # The room this pass asked for, and found, is taken by the load:
            # the next request that must make room asks for its own.
            self._copy_ahead.room_demand_tokens = 0
        return True

    def _early_admitted(self, entry: _Deferred) -> None:
        if entry.early is not None:
            self._early.admitted(entry.early)
            entry.early = None

    def _early_departed(self, entry: _Deferred) -> None:
        if entry.early is not None:
            self._early.departed(entry.early)
            entry.early = None

    def release_early_loads(self) -> None:
        """Before a cache reset: wait for the early copies in flight, give their
        pages back and let go of the locks of the committed ones. The requests
        stay known and are not issued for again."""
        if self._early is None:
            return
        self._early.release_all()
        for entry in self._pending.values():
            entry.early = None

    @property
    def loads_early(self) -> bool:
        return self._early is not None

    @property
    def num_early_in_flight(self) -> int:
        return 0 if self._early is None else self._early.num_inflight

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
        stats = self.stats
        entry = self._pending.get(req.rid)
        # A request passed over for its host load that comes here has none left.
        self._note_match(req, entry)
        if not self.defer_extends:
            if not (
                self.defer_loads
                and is_chunked
                and self._pass_deferred
                and self._may_pass_over(adder, req)
            ):
                return False
            # Host loads only: its extend's eviction is not looked at, but it
            # would hold the chunk slot, for its whole prompt, ahead of an older
            # request passed over in this pass.
            stats.extend_held_back += 1
            return self._pass_over_extend(req, entry)
        if not self._may_pass_over(adder, req):
            return False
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
            if entry is None and self._copies_busy:
                # It would be the one to ask for room, behind an earlier
                # demand's copies: see the module docstring.
                stats.refused_busy += 1
                return False
            # The oldest request passed over in this pass. Victims already copied
            # and acknowledged leave now, as its own eviction would have them;
            # the copies of the rest are issued at the end of the pass.
            copy_ahead.extend_room_demand_tokens = target
            if self._host_cannot_take_room():
                copy_ahead.extend_room_demand_tokens = 0
                stats.refused_host += 1
                return False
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
            self._no_pass_over
            # Both have already recorded this candidate (sharded scratch pages,
            # the delayer's negotiation): admission must go through.
            or adder.kv_shard_scratch_spec is not None
            or adder.prefill_delayer_single_pass is not None
        ):
            return False
        entry = self._pending.get(req.rid)
        if entry is not None and entry.batches >= self.max_batches:
            if not entry.expired:
                entry.expired = True
                self.stats.expired += 1
            return False
        return entry is not None or self.max_batches > 0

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
        self._no_pass_over = True
        self.stats.retried += 1
        if self._early is not None:
            # Nothing else runs in this pass: the copy the retry would issue and
            # wait for is already in flight. Wait for it here; the retry then
            # finds the prefix on device.
            self._early.settle(
                entry.early
                for entry in map(
                    self._pending.get, (req.rid for req in self._pass_deferred)
                )
                if entry is not None
            )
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
                # Admitted: the load, if any, holds its own locks by now.
                self._unpin(entry)
                self._early_admitted(entry)
                stats.admitted += 1
                stats.extend_admitted += entry.extend
                stats.admitted_batches += entry.batches
                stats.admitted_passes += entry.passes
                stats.max_batches = max(stats.max_batches, entry.batches)
        self._forget_departed(waiting_queue)
        # A pass that formed no batch and ended before it could try its
        # passed-over requests again: the next one passes nobody over.
        self._no_pass_over_next = (
            not formed and bool(self._pass_deferred) and not self._no_pass_over
        )
        if formed and self._pending:
            stats.batches_while_pending += 1
            for entry in self._pending.values():
                entry.batches += 1
        # Its evictions, those of its extend included, are counted when the
        # next pass begins.
        self._batch_formed = formed
        if self.defer_extends:
            if formed:
                self._note_batch(can_run_list)
            self._ask_extend_room(can_run_list)
        self._maybe_log()

    def note_chunk_cap(
        self, *, unused: bool, memory_refusal: bool = False, returned_tokens: int = 0
    ) -> None:
        """The pass ran a continuing chunk that chunk sharing capped. ``unused``:
        no waiting request joined it (``memory_refusal``: a refusal for memory
        ended admission); ``returned_tokens``: what the chunk then took back.
        Counters for the log line only."""
        stats = self.stats
        stats.chunk_caps += 1
        stats.chunk_caps_unused += unused
        stats.chunk_caps_memory_refusal += unused and memory_refusal
        stats.chunk_caps_returned += returned_tokens > 0
        stats.chunk_cap_tokens_returned += returned_tokens

    def _note_batch(self, can_run_list: list) -> None:
        """A batch was formed: its new tokens size the copy-ahead window's
        allocation reserve, and the reserve is read as the batch finds it."""
        copy_ahead = self._copy_ahead
        page_size = self._cache.page_size
        # What the batch's own allocation makes room for: a page per request on
        # top of its tokens (``_ask_extend_room`` counts the same).
        copy_ahead.note_batch(
            sum(req.extend_end - req.prefix_len + page_size for req in can_run_list)
        )
        stats = self.stats
        full_target, full_free, window_target, window_free = copy_ahead.reserve_levels()
        stats.reserve_full_target = full_target
        stats.reserve_window_target = window_target
        stats.reserve_samples += 1
        stats.reserve_full_sum += full_free
        stats.reserve_window_sum += window_free
        if full_target > 0:
            stats.reserve_full_min = (
                full_free
                if stats.reserve_full_min is None
                else min(stats.reserve_full_min, full_free)
            )
        if window_target > 0:
            stats.reserve_window_min = (
                window_free
                if stats.reserve_window_min is None
                else min(stats.reserve_window_min, window_free)
            )

    def _forget_departed(self, waiting_queue: Iterable[Req]) -> None:
        """Drop, and unpin, the passed-over requests no longer in the queue."""
        if not self._pending:
            return
        queued = {req.rid for req in waiting_queue}
        for rid in [rid for rid in self._pending if rid not in queued]:
            # Aborted, or taken out of the queue by something else.
            entry = self._pending.pop(rid)
            self._unpin(entry)
            self._early_departed(entry)
            self.stats.left_queue += 1

    # ----- the host pin of a passed-over request --------------------------------

    def _pin(self, req: Req, entry: _Deferred) -> None:
        """Host-lock the path of ``req``'s matched node, unless it already is:
        a host eviction takes no node of it, and no window slice, until
        ``_unpin``. A match that moved is locked before the old one is let go."""
        node_id = getattr(req, "best_match_node", None)
        if node_id is None or node_id == entry.pin_node:
            return
        from sglang_tpu.disaggregation.decode_dram_offload.radix_host_ops import (
            lock_host_path,
        )

        cache = self._cache
        locks = lock_host_path(cache, cache.tree_core.node_by_id(node_id))
        self._unpin(entry)
        entry.pin_node = node_id
        entry.pins = locks
        self.stats.pins_taken += 1

    def _unpin(self, entry: _Deferred) -> None:
        if entry.pin_node is None:
            return
        from sglang_tpu.disaggregation.decode_dram_offload.radix_host_ops import (
            unlock_host_path,
        )

        unlock_host_path(self._cache, entry.pins)
        entry.pin_node = None
        entry.pins = None
        self.stats.pins_released += 1

    def release_all_pins(self) -> int:
        """Unpin every passed-over request; the pins released. The requests stay
        known (their bound goes on) and are pinned again if passed over again.
        Before a cache reset, and when the host tier is stuck."""
        released = 0
        for entry in self._pending.values():
            if entry.pin_node is not None:
                self._unpin(entry)
                entry.pin_dropped = True
                released += 1
        return released

    @property
    def num_pinned(self) -> int:
        return sum(entry.pin_node is not None for entry in self._pending.values())

    def _note_match(self, req: Req, entry: Optional[_Deferred]) -> None:
        """Count a request passed over for its host load whose match now finds
        fewer cached tokens than when it was first passed over."""
        if entry is None or entry.extend or entry.lost:
            return
        if _matched_tokens(req) < entry.matched_tokens:
            entry.lost = True
            if entry.pin_dropped:
                self.stats.lost_unpinned += 1
            else:
                self.stats.lost_prefix += 1

    def _host_cannot_take_room(self) -> bool:
        """Whether the copies of the room just asked of the window would have to
        evict from the host tier, and may not."""
        if self.room_evicts_host:
            return False
        copy_ahead = self._copy_ahead
        return copy_ahead.demand_host_tokens() > copy_ahead.host_free_tokens()

    def _host_tier_stuck(self) -> bool:
        """Whether the host tier can make no room: a window copy found none even
        after evicting all it may since the last pass, or nothing is evictable
        and no page is free. Only asked while something is pinned."""
        copy_ahead = self._copy_ahead
        host_full = copy_ahead.num_host_full
        moved = host_full != self._seen_host_full
        self._seen_host_full = host_full
        if not self.num_pinned:
            return False
        cache = self._cache
        return moved or (
            not cache.tree_core.evictable_host_leaves
            and copy_ahead.host_free_tokens() < cache.page_size
        )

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

        copy_ahead = self._copy_ahead
        reserve = (
            copy_ahead.num_free_ahead_tokens,
            copy_ahead.num_reserve_window_tokens,
            copy_ahead.num_reserve_copies,
            copy_ahead.num_reserve_stuck,
            copy_ahead.num_waits_blocked,
            copy_ahead.num_waits_behind_forward,
        )
        (
            freed_full,
            freed_window,
            reserve_copies,
            reserve_stuck,
            waits_blocked,
            waits_behind_forward,
        ) = (now_ - seen for now_, seen in zip(reserve, self._seen_reserve))
        self._seen_reserve = reserve
        poll_ends = dict(copy_ahead.reserve_poll_ends)
        ended = {
            end: count - self._seen_reserve_poll_ends.get(end, 0)
            for end, count in poll_ends.items()
        }
        self._seen_reserve_poll_ends = poll_ends
        samples = max(stats.reserve_samples, 1)
        if cache_wait_diag.logs_on_this_rank():
            logger.info(
                "Prefill defer diag over %.0fs: passes %d, batches %d; requests "
                "deferred %d in %d deferrals; admitted after deferral %d, waited "
                "%d batches / %d passes in all, at most %d batches; batches "
                "launched with a deferred request pending %d; host loads with "
                "room free %d, with room freed at once %d; retried with nothing "
                "else to run %d, reached the bound of %d batches %d, left the "
                "queue %d, budget not read %d; host pins taken %d, released %d, "
                "held now %d, dropped with the host tier stuck on %d passes; "
                "deferrals refused: the host tier could not take the room %d, "
                "copies in flight %d; lost their prefix while deferred %d (and "
                "after their pin was dropped %d); host loads held behind a "
                "deferred request %d; extends: requests "
                "deferred %d in %d deferrals, admitted after deferral %d, room "
                "free %d, freed at once %d, admitted into a batch that evicts "
                "anyway %d, held behind a deferred request %d, next chunks' room "
                "asked on %d passes for %d tokens; early loads: issued %d for %d "
                "tokens (with window copies in flight above the threshold %d), "
                "acknowledged before admission %d for %d tokens, admitted with "
                "the prefix on device %d, admitted while still pending %d, "
                "released without admission %d (and left in the cache %d), "
                "copies waited for %d, passes-over with the copy in flight %d, "
                "not issued: targets not free %d, not a load it issues %d, in "
                "flight now %d; room: batches %d, served from free room %d, "
                "evicted for room %d, of those waited for a copy %d; ack waits "
                "that blocked %d, of those behind a running forward %d; reserve "
                "of %d batches: target full %d / window %d tokens, free at batch "
                "time mean full %d / window %d, lowest full %d / window %d, freed "
                "ahead full %d / window %d tokens, copies issued ahead %d, "
                "window reserve dropped %d, below target at %d polls: the rest on "
                "its way %d, the walk covered it %d, the walk stopped at nothing "
                "evictable %d, a copy in flight %d, a copy not issued %d, nothing "
                "freed %d; chunk sharing: chunks capped %d, cap "
                "unused %d (admission ended by a refusal for memory %d), taken "
                "back %d for %d tokens; pending now %d",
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
                self.max_batches,
                stats.expired,
                stats.left_queue,
                stats.unsupported,
                stats.pins_taken,
                stats.pins_released,
                self.num_pinned,
                stats.pins_dropped_stuck,
                stats.refused_host,
                stats.refused_busy,
                stats.lost_prefix,
                stats.lost_unpinned,
                stats.held_back,
                stats.extend_requests,
                stats.extend_deferrals,
                stats.extend_admitted,
                stats.extend_ready,
                stats.extend_made_ready,
                stats.extend_joined,
                stats.extend_held_back,
                stats.ahead_passes,
                stats.ahead_tokens,
                stats.early_issued,
                stats.early_issued_tokens,
                stats.early_issued_busy,
                stats.early_acked,
                stats.early_acked_tokens,
                stats.early_admitted,
                stats.early_admitted_pending,
                stats.early_released,
                stats.early_left_cached,
                stats.early_waits,
                stats.early_deferrals,
                stats.early_no_room,
                stats.early_declined,
                self.num_early_in_flight,
                stats.room_batches,
                stats.room_batches - stats.room_evicted,
                stats.room_evicted,
                stats.room_waited,
                waits_blocked,
                waits_behind_forward,
                copy_ahead.reserve_ahead_batches,
                stats.reserve_full_target,
                stats.reserve_window_target,
                stats.reserve_full_sum // samples,
                stats.reserve_window_sum // samples,
                -1 if stats.reserve_full_min is None else stats.reserve_full_min,
                -1 if stats.reserve_window_min is None else stats.reserve_window_min,
                freed_full,
                freed_window,
                reserve_copies,
                reserve_stuck,
                sum(ended.values()),
                ended["on_its_way"],
                ended["covered"],
                ended["no_victim"],
                ended["copy_in_flight"],
                ended["copy_not_issued"],
                ended["nothing_freed"],
                stats.chunk_caps,
                stats.chunk_caps_unused,
                stats.chunk_caps_memory_refusal,
                stats.chunk_caps_returned,
                stats.chunk_cap_tokens_returned,
                len(self._pending),
            )
        stats.reset()


def _matched_tokens(req: Any) -> int:
    """Cached tokens the request's match found: its device prefix and host hit,
    as ``add_one_req`` holds them before a load."""
    return int(getattr(req, "prefix_len", 0) or 0) + int(
        getattr(req, "host_hit_length", 0) or 0
    )


def _release_pins_before_reset(cache: Any, deferral: HostLoadDeferral) -> None:
    """Have ``cache.reset`` let go of the deferral's host pins first, while the
    nodes they lock still exist, and of its early loads (their copies waited
    for, their pages given back). On this cache object only."""

    def reset(*args, **kwargs):
        deferral.release_early_loads()
        deferral.release_all_pins()
        return type(cache).reset(cache, *args, **kwargs)

    cache.reset = reset


def deferral_unsupported_reason(scheduler: Any) -> Optional[str]:
    """Why ``scheduler``'s engine cannot defer host loads, or None."""
    from sglang.srt.disaggregation.mode import DisaggregationMode

    if scheduler.disaggregation_mode != DisaggregationMode.PREFILL:
        return "it is for P/D prefill engines"
    cache = scheduler.tree_cache
    if not getattr(cache, "is_write_back", False):
        return "it is for the write_back policy"
    if getattr(cache, "_write_back_copy_ahead", None) is None:
        return "it needs the TPU DMA write_back copy-ahead cache"
    if cache.buffer_pipeline is not None or cache.linker is not None:
        return "it does not support the buffer-mode host pipeline or a linker"
    if getattr(cache.token_to_kv_pool_allocator, "kv_free_fence", None) is None:
        # The fence is what tells pages a running forward may still write from
        # free ones; the room test reads its held pages.
        return "it needs the KV free fence"
    return None


def _is_write_back_prefill(scheduler: Any) -> bool:
    """Whether ``scheduler`` is a P/D prefill whose cache writes back. Everything
    here is for those engines only; any other engine is left as it is, silently."""
    from sglang.srt.disaggregation.mode import DisaggregationMode

    return scheduler.disaggregation_mode == DisaggregationMode.PREFILL and bool(
        getattr(scheduler.tree_cache, "is_write_back", False)
    )


def _load_early(cache: Any) -> bool:
    """Whether early loads are on: wherever host loads are deferred and the cache
    can issue them."""
    from sglang_tpu.prefill_defer_load_early import early_load_unsupported_reason

    reason = early_load_unsupported_reason(cache)
    if reason is not None:
        logger.warning("Prefill early host loads are off: %s.", reason)
        return False
    return True


def attach_host_load_deferral(scheduler: Any) -> Optional[HostLoadDeferral]:
    """The deferral of ``scheduler``'s P/D prefill loop, else None.

    There is no switch: a P/D prefill engine whose cache's write policy is
    write_back gets host-load deferral, extend deferral, early host loads and,
    in its copy-ahead window, batched window backups. An engine that is not such
    a prefill is not touched and nothing is logged; one that is, and lacks a
    precondition, logs which and keeps the unmodified path for that behaviour.
    Mode, policy and cache are the same on every rank, so is what is attached."""
    if not _is_write_back_prefill(scheduler):
        return None
    cache = scheduler.tree_cache
    copy_ahead = getattr(cache, "_write_back_copy_ahead", None)
    if copy_ahead is not None:
        # Needs the window only, not the deferral's other preconditions. Before
        # the loop's first pass, so before any eviction a request causes.
        copy_ahead.batch_window_backups = True
        logger.info(
            "HiCache write_back: a window eviction issues its victims' backups "
            "together and waits once."
        )
    reason = deferral_unsupported_reason(scheduler)
    if reason is not None:
        logger.warning("Prefill host-load and extend deferral is off: %s.", reason)
        return None
    max_batches = tpu_envs.SGLANG_TPU_PREFILL_DEFER_HOST_LOADS_MAX_BATCHES.get()
    ahead_chunks = tpu_envs.SGLANG_TPU_PREFILL_DEFER_EXTEND_AHEAD_CHUNKS.get()
    deferral = HostLoadDeferral(
        cache=cache,
        copy_ahead=copy_ahead,
        max_batches=0 if max_batches is None else max_batches,
        defer_loads=True,
        defer_extends=True,
        ahead_chunks=0 if ahead_chunks is None else ahead_chunks,
        room_evicts_host=bool(tpu_envs.SGLANG_TPU_PREFILL_DEFER_ROOM_EVICTS_HOST.get()),
        busy_copy_tokens=tpu_envs.SGLANG_TPU_PREFILL_DEFER_BUSY_COPY_TOKENS.get(),
        load_early=_load_early(cache),
    )
    _release_pins_before_reset(cache, deferral)
    reserve_batches = tpu_envs.SGLANG_TPU_HICACHE_RESERVE_AHEAD_BATCHES.get()
    # With the deferral: its passes tell the window the size of each batch.
    copy_ahead.reserve_ahead_batches = max(0, int(reserve_batches or 0))
    if copy_ahead.reserve_ahead_batches > 0:
        logger.info(
            "HiCache write_back allocation reserve: a pool an allocation came up "
            "short in is kept %d batches of new tokens ahead; the victims are "
            "copied without a wait and leave once every rank acknowledged the copy.",
            copy_ahead.reserve_ahead_batches,
        )
    logger.info(
        "Prefill host-load deferral: a queued request whose host load-back "
        "must first make room is passed over while at most %d batches are "
        "launched, its host prefix pinned; the room's copies %s.",
        deferral.max_batches,
        "may evict from the host tier"
        if deferral.room_evicts_host
        else "take free host room only",
    )
    if deferral.loads_early:
        logger.info(
            "Prefill early host loads: the host-to-device copy of a "
            "passed-over request is issued when its room is free, into pages "
            "kept out of the tree until every rank acknowledged it."
        )
    logger.info(
        "Prefill extend deferral: a queued request whose new tokens would "
        "make the batch evict is passed over while at most %d batches are "
        "launched; the room of the next %d chunks of a request left "
        "mid-prompt is copied ahead.",
        deferral.max_batches,
        deferral.ahead_chunks,
    )
    return deferral
