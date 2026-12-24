"""PPFORM lines: where the first stage of a pipeline prefill spends the host
time between two launches, and why a batch-formation pass with work queued
launched nothing.

Measurement only (SGLANG_PP_PREFILL_FORM_DIAG, default off). It reads host
clocks and the counters the scheduler already keeps: no device sync, and no
effect on what is scheduled, in which order, or what the stages exchange. Only
the first stage's attention rank 0 builds one; every other rank, and every
rank with the env off, keeps ``Scheduler._pp_form_diag`` at None.

Three lines, all single-line ``key=value``:

``PPFORM launch``   one per launched micro-batch: the host time since the
                    previous launch, split over the loop's segments.
``PPFORM stall``    one per run of formation passes that launched nothing for
                    the same reason at the same request while work was queued,
                    written when the run ends (``end=launch|change|drained``),
                    and once per ``_TICK_S`` while it lasts (``end=tick``).
``PPFORM release``  one per released request: its hold after the result point,
                    split at the consensus of the stages' senders.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

logger = logging.getLogger(__name__)

PREFIX = "PPFORM"

# A stall still running is written this often. Arbitrary: short against the
# gaps looked for (0.3 s and up), long against a pass (a few ms).
_TICK_S = 1.0
# A launch names at most this many reasons of the empty passes before it.
_MAX_WHY = 3
_MAX_RID_CHARS = 48
# Bound on the requests remembered as counted (`host=` of a launch); one that
# never reaches a release would stay otherwise.
_MAX_HOST_COUNTED = 4096

# --- Loop segments -----------------------------------------------------------
# The first group is switched by `mark` at the loop's own boundaries; the
# second is entered from inside any of them (`_TIMED_CALLS`) and is taken out
# of the segment it interrupts, so the segments of one launch add up to its
# `dt_ms`.
SEG_INGEST = "ingest"  # requests in, capacity digest, fence poll
SEG_BOOT = "boot"  # bootstrapped requests to the waiting queue
SEG_VOTE = "vote"  # sender polls, release consensus, control send
SEG_RELEASE = "release"  # releasing the concluded transfers
SEG_CHUNK = "chunk"  # checkpoint and send of the chunk launched last
SEG_HIEVT = "hievt"  # host cache tier acks
SEG_FORM = "form"  # batch formation, less the nested segments
SEG_XCHG = "xchg"  # activations in, fence record, proxy send work
SEG_LAUNCH = "launch"  # the forward's dispatch and the sender's stage report
SEG_HANDOFF = "handoff"  # activations to the next stage
SEG_SLOT = "slot"  # waiting for the oldest micro-batch's result
SEG_RESULT = "result"  # processing that result
SEG_CTL = "ctl"  # control send after the forward, release requests
SEG_OTHER = "other"
SEG_MATCH = "match"  # prefix matches
SEG_EVICT = "evict"  # eviction for an allocation, with its write-backs
SEG_HOSTLOAD = "hostload"  # host-to-chip prefix load, less eviction and fence
SEG_FENCE = "fence"  # the KV free fence's device syncs

SEGMENTS: Tuple[str, ...] = (
    SEG_FORM,
    SEG_MATCH,
    SEG_EVICT,
    SEG_HOSTLOAD,
    SEG_FENCE,
    SEG_SLOT,
    SEG_RESULT,
    SEG_RELEASE,
    SEG_VOTE,
    SEG_CHUNK,
    SEG_HIEVT,
    SEG_INGEST,
    SEG_BOOT,
    SEG_XCHG,
    SEG_LAUNCH,
    SEG_HANDOFF,
    SEG_CTL,
    SEG_OTHER,
)

# Methods timed as nested segments: (owner, name, segment). They are wrapped on
# the instance, so the classes (some of them outside this package) stay as
# they are and nothing is wrapped with the env off.
_TREE_CACHE = "tree_cache"
_FENCE = "pp_kv_free_fence"
_TIMED_CALLS: Tuple[Tuple[str, str, str], ...] = (
    (_TREE_CACHE, "match_prefix", SEG_MATCH),
    (_TREE_CACHE, "evict", SEG_EVICT),
    (_TREE_CACHE, "evict_for_alloc", SEG_EVICT),
    (_TREE_CACHE, "reclaim_jointly", SEG_EVICT),
    (_TREE_CACHE, "evict_pool_shortfalls", SEG_EVICT),
    (_TREE_CACHE, "init_load_back", SEG_HOSTLOAD),
    (_TREE_CACHE, "load_back", SEG_HOSTLOAD),
    (_TREE_CACHE, "ready_to_load_host_cache", SEG_HOSTLOAD),
    (_FENCE, "wait_for_in_flight", SEG_FENCE),
)

# --- Reasons of a pass that launched nothing ----------------------------------
# Each is one exit of `event_loop_pp_disagg_prefill` or
# `Scheduler._get_new_batch_prefill_raw`, named where that exit is taken.
PAUSED = "paused"
BATCH_FULL = "batch_full"
MIN_FREE_SLOTS = "min_free_slots"
MB_ROWS_FULL = "mb_rows_full"
NO_FREE_ROW = "no_free_row"
RUNNING_CAP = "running_cap"
ROW_LIMIT = "row_limit"
TEST_RETRACT = "test_retract"
POLICY_BOUND = "policy_bound"
PASS_BUDGET = "pass_budget"
CHUNK_STEP_BUDGET = "chunk_step_budget"
CHUNK_NO_MEMORY = "chunk_no_memory"
LORA_SKIP = "lora_skip"
POOL_MODE_SKIP = "pool_mode_skip"
SHARE_SKIP = "share_skip"
STORAGE_PREFETCH = "storage_prefetch"
ADDER_DEFER = "adder_defer"
PREFETCH_AFTER_HIT_LOSS = "prefetch_after_hit_loss"
STORAGE_STAGING = "storage_staging"
MEM_PREFILL_BUDGET = "mem_prefill_budget"
MEM_PREFILL_ALLOC = "mem_prefill_alloc"
MEM_LOAD_BACK_BUDGET = "mem_load_back_budget"
MEM_STATE_SLOTS = "mem_state_slots"
NO_TOKEN = "no_token"
HOST_LOAD_RETRY = "host_load_retry"
ADDER_OTHER = "adder_other"
UNSCHEDULABLE = "unschedulable"
NO_CANDIDATE = "no_candidate"

REASONS: Tuple[str, ...] = (
    PAUSED,
    BATCH_FULL,
    MIN_FREE_SLOTS,
    MB_ROWS_FULL,
    NO_FREE_ROW,
    RUNNING_CAP,
    ROW_LIMIT,
    TEST_RETRACT,
    POLICY_BOUND,
    PASS_BUDGET,
    CHUNK_STEP_BUDGET,
    CHUNK_NO_MEMORY,
    LORA_SKIP,
    POOL_MODE_SKIP,
    SHARE_SKIP,
    STORAGE_PREFETCH,
    ADDER_DEFER,
    PREFETCH_AFTER_HIT_LOSS,
    STORAGE_STAGING,
    MEM_PREFILL_BUDGET,
    MEM_PREFILL_ALLOC,
    MEM_LOAD_BACK_BUDGET,
    MEM_STATE_SLOTS,
    NO_TOKEN,
    HOST_LOAD_RETRY,
    ADDER_OTHER,
    UNSCHEDULABLE,
    NO_CANDIDATE,
)

# `PrefillAdder.refusal` where `add_one_req` returns NO_TOKEN.
_REFUSALS = {
    "prefill_budget": MEM_PREFILL_BUDGET,
    "prefill_alloc": MEM_PREFILL_ALLOC,
    "load_back_budget": MEM_LOAD_BACK_BUDGET,
    "state_slots": MEM_STATE_SLOTS,
}


def row_limit_reason(
    *, admitted: int, mb_room: int, free_rows: int, cap_room: Optional[int]
) -> str:
    """Which term of `Scheduler.get_num_allocatable_reqs` leaves no row for one
    more request beside the ``admitted`` ones: the micro-batch's size, the
    request rows, or the running cap of a pipeline prefill. In that order, the
    order a term at its limit stops the others from mattering."""
    if mb_room <= admitted:
        return MB_ROWS_FULL
    if free_rows <= admitted:
        return NO_FREE_ROW
    if cap_room is not None and cap_room <= admitted:
        return RUNNING_CAP
    # A beam width, or a term this reading does not see.
    return ROW_LIMIT


def chunk_parked_reason(adder: Any) -> str:
    """Why the continuing request's next chunk is not in the pass.
    `PrefillAdder.add_chunked_req` sets ``chunked_req_waits`` when the memory
    budget holds the chunk back. An adder that returns the request before
    that (the pipeline adder, whose step cost model left the chunk no tokens
    within the step target) leaves it unset."""
    if getattr(adder, "chunked_req_waits", False):
        return CHUNK_NO_MEMORY
    return CHUNK_STEP_BUDGET


def add_result_reason(result_name: str, adder: Any) -> str:
    """The reason behind an `AddReqResult` (by name) with which ``adder``
    did not admit a request."""
    if result_name == "UNSCHEDULABLE":
        return UNSCHEDULABLE
    refusal = getattr(adder, "refusal", None)
    if result_name == "NO_TOKEN":
        return _REFUSALS.get(refusal, NO_TOKEN)
    if refusal == "load_retry":
        # The host load was not committed and admission retries.
        return HOST_LOAD_RETRY
    return ADDER_OTHER


def _needs_host_load(req: Any) -> bool:
    needs = getattr(req, "needs_host_load_back", None)
    return bool(needs()) if callable(needs) else False


def format_line(kind: str, fields: Iterable[Tuple[str, Any]]) -> str:
    """``PPFORM <kind> key=value ...``; floats to 0.1, None as -1."""
    parts = [PREFIX, kind]
    for key, value in fields:
        if value is None:
            value = -1
        elif isinstance(value, bool):
            value = int(value)
        elif isinstance(value, float):
            value = f"{value:.1f}"
        parts.append(f"{key}={value}")
    return " ".join(parts)


class _Stall:
    """A run of empty passes with one reason at one request."""

    __slots__ = ("key", "start", "pre_ms", "passes", "last_emit", "fields")

    def __init__(self, key, start: float, pre_ms: float, fields) -> None:
        self.key = key
        self.start = start
        self.pre_ms = pre_ms
        self.passes = 0
        self.last_emit = start
        self.fields = fields


class PPFormDiag:
    """See the module docstring. One per scheduler, driven by its loop thread."""

    def __init__(
        self,
        scheduler: Any,
        *,
        emit: Optional[Callable[[str], None]] = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._sched = scheduler
        self._emit_line = emit if emit is not None else logger.info
        self._clock = clock
        self._thread = threading.get_ident()
        # Segment clock.
        self._seg = SEG_OTHER
        self._seg_start = clock()
        self._stack: List[str] = []
        self._acc: Dict[str, float] = dict.fromkeys(SEGMENTS, 0.0)
        # Since the previous launch.
        self._last_launch = self._seg_start
        self._empty: Dict[str, int] = {}
        # The exit the pass in progress took, if it told.
        self._stop: Optional[Tuple[str, Any, Any, bool]] = None
        self._stall: Optional[_Stall] = None
        self._formed_infl = 0
        # Requests whose host load a launch line has counted, until released.
        self._host_counted: set = set()
        # Release consensus, by vote id.
        self._own_vote: Dict[int, float] = {}
        self._consensus: Dict[int, float] = {}
        self._failed = False

    # --- Segment clock --------------------------------------------------------

    def mark(self, seg: str) -> None:
        """The loop enters ``seg``."""
        now = self._clock()
        self._acc[self._seg] += now - self._seg_start
        self._seg_start = now
        self._seg = seg

    def _enter(self, seg: str) -> None:
        self._stack.append(self._seg)
        self.mark(seg)

    def _exit(self) -> None:
        self.mark(self._stack.pop())

    def timed(self, seg: str, func: Callable) -> Callable:
        """``func`` with its time on the loop thread taken as ``seg``."""

        def call(*args, **kwargs):
            if threading.get_ident() != self._thread:
                return func(*args, **kwargs)
            self._enter(seg)
            try:
                return func(*args, **kwargs)
            finally:
                self._exit()

        call.__wrapped__ = func
        return call

    def attach(self) -> None:
        """Time the nested segments' calls and say which ones exist here."""
        timed, missing = [], []
        for owner_name, name, seg in _TIMED_CALLS:
            owner = getattr(self._sched, owner_name, None)
            func = getattr(owner, name, None) if owner is not None else None
            try:
                if not callable(func):
                    raise AttributeError(name)
                setattr(owner, name, self.timed(seg, func))
                timed.append(name)
            except (AttributeError, TypeError):
                missing.append(name)
        sched = self._sched
        # The store stamps the other stages' votes as they arrive.
        track = getattr(
            getattr(sched, "_pp_transfer_votes", None), "track_peer_put_times", None
        )
        if callable(track):
            track()
        self._emit(
            "init",
            [
                ("tick_s", _TICK_S),
                ("tree", type(getattr(sched, _TREE_CACHE, None)).__name__),
                ("fence", getattr(sched, _FENCE, None) is not None),
                ("loop", getattr(sched, "pp_loop_size", None)),
                ("runcap", getattr(sched, "pp_prefill_running_cap", None)),
                ("votes_stamped", callable(track)),
                ("timed", ",".join(timed) or "none"),
                ("untimed", ",".join(missing) or "none"),
            ],
        )

    # --- Batch formation --------------------------------------------------------

    def stop(
        self, reason: str, req: Any = None, adder: Any = None, matched: bool = False
    ) -> None:
        """The pass in progress ends, or passes over ``req``, for ``reason``.
        The last one told before a pass comes back empty is its reason.
        ``matched``: the pass has matched the request's prefix."""
        self._stop = (reason, req, adder, matched)

    def stop_rows(
        self,
        running_bs: int,
        running_batch: Any,
        req: Any = None,
        adder: Any = None,
        num_held_rows: int = 0,
    ) -> None:
        """`stop` for a pass `get_num_allocatable_reqs` left no row."""
        try:
            reason = self._row_limit_reason(
                running_bs, running_batch, adder, num_held_rows
            )
        except Exception as exc:  # a scheduler this reading does not fit
            self._fail(exc)
            reason = ROW_LIMIT
        self.stop(reason, req, adder)

    def stop_add_result(self, result: Any, req: Any, adder: Any) -> None:
        """`stop` at a request `add_one_req` did not admit."""
        self.stop(add_result_reason(result.name, adder), req, adder, True)

    def _row_limit_reason(
        self, running_bs: int, running_batch: Any, adder: Any, num_held_rows: int
    ) -> str:
        # The terms of `Scheduler.get_num_allocatable_reqs`, read again.
        from sglang.srt.runtime_context import get_parallel

        sched = self._sched
        admitted = getattr(adder, "can_run_list", ())
        pool = sched.req_to_token_pool
        beams = sched.beam_coordinator
        free_rows = (
            pool.available_size()
            + num_held_rows
            - beams.pending_member_rows(running_batch or sched.running_batch)
            - beams.pending_member_rows_of(admitted)
        )
        cap_room = None
        if sched.pp_prefill_running_cap is not None:
            running, _, _ = self._rows()
            cap_room = sched.pp_prefill_running_cap - running + num_held_rows
        return row_limit_reason(
            admitted=len(admitted),
            mb_room=get_parallel().pp_max_micro_batch_size - running_bs,
            free_rows=free_rows,
            cap_room=cap_room,
        )

    def formed(self, mb_id: int, batch: Any) -> None:
        """A formation pass is over, with ``batch`` to launch or None."""
        stop, self._stop = self._stop, None
        if self._failed:
            return
        try:
            self._formed(mb_id, batch, stop)
        except Exception as exc:
            self._fail(exc)

    def _formed(self, mb_id: int, batch: Any, stop) -> None:
        now = self._clock()
        sched = self._sched
        self._formed_infl = self._in_flight()
        if batch is not None:
            self._end_stall("launch", now)
            return
        chunked = getattr(sched, "chunked_req", None)
        if not len(sched.waiting_queue) and chunked is None:
            # Nothing to launch is not a stall.
            self._end_stall("drained", now)
            return
        reason, req, adder, matched = stop or (NO_CANDIDATE, None, None, False)
        blocker = "queue"
        if req is None:
            if chunked is not None:
                req, blocker = chunked, "chunk"
            else:
                req, blocker = next(iter(sched.waiting_queue), None), "head"
        elif req is chunked:
            blocker = "chunk"
        self._empty[reason] = self._empty.get(reason, 0) + 1
        key = (reason, getattr(req, "rid", None))
        stall = self._stall
        if stall is not None and stall.key != key:
            self._end_stall("change", now)
            stall = None
        if stall is None:
            stall = self._stall = _Stall(
                key,
                now,
                1e3 * (now - self._last_launch),  # since the previous launch
                self._stall_fields(mb_id, req, blocker, adder, matched),
            )
        stall.passes += 1
        if now - stall.last_emit >= _TICK_S:
            self._emit_stall(stall, "tick", now)
            stall.last_emit = now

    def _end_stall(self, end: str, now: float) -> None:
        stall, self._stall = self._stall, None
        if stall is not None:
            self._emit_stall(stall, end, now)

    def _emit_stall(self, stall: _Stall, end: str, now: float) -> None:
        self._emit(
            "stall",
            [
                ("reason", stall.key[0]),
                ("end", end),
                ("passes", stall.passes),
                ("ms", 1e3 * (now - stall.start)),
                ("pre_ms", stall.pre_ms),
                *stall.fields,
            ],
        )

    def _stall_fields(
        self, mb_id: int, req: Any, blocker: str, adder: Any, matched: bool
    ) -> List:
        """The state a stall starts in. ``chip`` and ``host`` are the request's
        cached prefix on the chips and the part of it still to load from the
        host tier, as its last prefix match left them (``m=0``: not matched in
        this pass, so they may be stale or unset)."""
        sched = self._sched
        fields: List[Tuple[str, Any]] = [("mb", mb_id)]
        if req is not None:
            isl = len(req.origin_input_ids)
            chip = int(getattr(req, "prefix_len", 0) or 0)
            host = int(getattr(req, "host_hit_length", 0) or 0)
            if not _needs_host_load(req):
                host = 0
            fields += [
                ("rid", str(req.rid)[:_MAX_RID_CHARS]),
                ("blk", blocker),
                ("m", matched),
                ("isl", isl),
                ("new", max(isl + len(req.output_ids) - chip - host, 0)),
                ("chip", chip),
                ("host", host),
            ]
        else:
            fields += [("rid", "none"), ("blk", "none")]
        fields += self._pool_fields()
        running, transferring, held = self._rows()
        bootstrap = getattr(sched, "disagg_prefill_bootstrap_queue", None)
        fields += [
            ("run", running),
            ("runcap", sched.pp_prefill_running_cap),
            ("xfer", transferring),
            ("held", held),
            ("bootq", len(bootstrap.queue) if bootstrap is not None else None),
            ("q", len(sched.waiting_queue)),
            ("infl", self._formed_infl),
            ("lim", self._step_limit(adder)),
            ("remchunk", getattr(adder, "rem_chunk_tokens", None)),
        ]
        return fields

    def _pool_fields(self) -> List[Tuple[str, Any]]:
        stats = self._sched.pool_stats_observer.get_pool_stats()
        return [
            ("pfree", stats.full_available_size),
            ("pevict", stats.full_evictable_size),
            ("plock", stats.full_num_used),
            ("pcap", stats.full_capacity),
        ]

    def _rows(self) -> Tuple[int, int, int]:
        """Requests before their result point (what the running cap counts),
        transferring after it, and aborted ones held until their senders drain."""
        sched = self._sched
        pool = sched.req_to_token_pool
        transferring = len(sched.disagg_prefill_transfer_queue)
        held = len(sched._deferred_chunked_sender_aborts)
        used = pool.size + getattr(pool, "pre_alloc_size", 0) - pool.available_size()
        return used - transferring - held, transferring, held

    def _in_flight(self) -> int:
        """Micro-batch slots whose launched batch has no processed result."""
        sched = self._sched
        return sum(
            batch is not None and batch is not done
            for batch, done in zip(sched.mbs, sched.last_mbs)
        )

    def _step_limit(self, adder: Any = None) -> Optional[int]:
        """The chunk scheduler's pending-step limit of this pass, where the
        platform sizes pipeline chunks by a step cost model."""
        limit = getattr(adder, "step_limit", None)
        if limit is None:
            extension = getattr(self._sched, "scheduler_extension", None)
            limit = getattr(extension, "step_limit", None)
        return limit

    # --- Launch -----------------------------------------------------------------

    def launched(self, mb_id: int, batch: Any) -> None:
        """``batch`` is launched: write the host time since the launch before."""
        now = self._clock()
        self._acc[self._seg] += now - self._seg_start
        self._seg_start = now
        acc, self._acc = self._acc, dict.fromkeys(SEGMENTS, 0.0)
        empty, self._empty = self._empty, {}
        last, self._last_launch = self._last_launch, now
        if self._failed:
            return
        try:
            self._emit(
                "launch", self._launch_fields(mb_id, batch, acc, empty, now - last)
            )
        except Exception as exc:
            self._fail(exc)

    def _launch_fields(self, mb_id, batch, acc, empty, dt: float) -> List:
        """``prefix``: the tokens on the chips behind the batch's new ones (the
        cached prefix and, for a continuing prompt, its earlier chunks).
        ``host``: the part of it loaded from the host tier for this launch,
        counted in the first batch of a request only. ``infl``: micro-batches
        in flight with this one."""
        sched = self._sched
        reqs = batch.reqs
        why = sorted(empty.items(), key=lambda item: -item[1])[:_MAX_WHY]
        host = 0
        for req in reqs:
            loaded = int(getattr(req, "host_loaded_length", 0) or 0)
            if loaded and req.rid not in self._host_counted:
                if len(self._host_counted) >= _MAX_HOST_COUNTED:
                    self._host_counted.clear()
                self._host_counted.add(req.rid)
                host += loaded
        fields: List[Tuple[str, Any]] = [
            ("mb", mb_id),
            ("dt_ms", 1e3 * dt),
            ("empty", sum(empty.values())),
            ("why", ",".join(f"{r}:{n}" for r, n in why) or "none"),
            ("bs", len(reqs)),
            ("new", getattr(batch, "extend_num_tokens", None)),
            ("prefix", sum(int(getattr(r, "prefix_len", 0) or 0) for r in reqs)),
            ("host", host),
            ("q", len(sched.waiting_queue)),
            ("infl", self._formed_infl),
            ("lim", self._step_limit()),
        ]
        fields += [(seg, 1e3 * acc[seg]) for seg in SEGMENTS]
        return fields

    # --- Release consensus ----------------------------------------------------

    def votes_polled(self, votes: Any, keys: Iterable[int]) -> None:
        """This stage has voted on what its senders concluded, of ``keys``."""
        now = None
        for key in keys:
            if key not in self._own_vote and key in votes:
                if now is None:
                    now = self._clock()
                self._own_vote[key] = now

    def consensus_formed(self, consensus: Dict[int, bool]) -> None:
        """Every stage's vote on these ids was in the store at this pass."""
        if not consensus:
            return
        now = self._clock()
        for key in consensus:
            self._consensus.setdefault(key, now)

    def released(self, released: Iterable[Any], consensus: Dict[int, bool]) -> None:
        """``released`` left the transfer queue by ``consensus``."""
        votes = getattr(self._sched, "_pp_transfer_votes", None)
        last_put = getattr(votes, "pop_last_peer_put_time", None)
        try:
            for req in released:
                self._host_counted.discard(req.rid)
                if not self._failed:
                    self._emit("release", self._release_fields(req, last_put))
        except Exception as exc:
            self._fail(exc)
        # The stage forgets its votes on the whole consensus with this pass.
        for key in consensus:
            self._own_vote.pop(key, None)
            self._consensus.pop(key, None)
            if last_put is not None:
                last_put(key)

    def _release_fields(self, req: Any, last_put) -> List[Tuple[str, Any]]:
        """From the request's result point (its entry to the transfer queue):
        ``res_own_ms`` to this stage's own vote, ``res_all_ms`` to the last
        stage's vote reaching this stage's store, ``all_seen_ms`` from there to
        the pass that formed the consensus, ``seen_rel_ms`` to the release.
        Votes are cast and read once per pass, so ``res_own_ms`` and
        ``all_seen_ms`` include the wait for the next pass."""
        ts = req.time_stats
        key = req.pp_transfer_vote_id
        result = ts.prefill_transfer_queue_entry_time
        own = self._own_vote.get(key)
        seen = self._consensus.get(key)
        peers = last_put(key) if last_put is not None else None
        # None with a store that does not stamp its peers' votes.
        everyone = max(own, peers) if own and peers else None

        def ms(start: Optional[float], end: Optional[float]) -> Optional[float]:
            if start is None or end is None or not start or not end:
                return None
            return 1e3 * (end - start)

        return [
            ("rid", str(req.rid)[:_MAX_RID_CHARS]),
            ("vote", key),
            ("ok", not _is_abort(req)),
            ("res_own_ms", ms(result, own)),
            ("res_all_ms", ms(result, everyone)),
            ("all_seen_ms", ms(everyone, seen)),
            ("res_seen_ms", ms(result, seen)),
            ("seen_rel_ms", ms(seen, ts.completion_time)),
            ("hold_ms", ms(result, ts.completion_time)),
        ]

    # --- Output -----------------------------------------------------------------

    def _emit(self, kind: str, fields: Iterable[Tuple[str, Any]]) -> None:
        self._emit_line(format_line(kind, fields))

    def _fail(self, exc: Exception) -> None:
        """Stop writing after one line; the loop goes on as without the env."""
        if not self._failed:
            self._failed = True
            self._emit("error", [("exc", repr(exc)[:200].replace(" ", "_"))])


def _is_abort(req: Any) -> bool:
    from sglang.srt.managers.req_types import FINISH_ABORT

    return isinstance(req.finished_reason, FINISH_ABORT)


def maybe_create_pp_form_diag(scheduler: Any) -> Optional[PPFormDiag]:
    """The first stage's diag on its attention rank 0 with the env on, else None."""
    from sglang.srt.environ import envs

    if not envs.SGLANG_PP_PREFILL_FORM_DIAG.get():
        return None
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    if (
        not scheduler.pp_group.is_first_rank
        or parallel.attn_tp_rank != 0
        or parallel.attn_cp_rank != 0
    ):
        return None
    diag = PPFormDiag(scheduler)
    diag.attach()
    return diag
