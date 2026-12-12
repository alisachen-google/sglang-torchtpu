# SPDX-License-Identifier: Apache-2.0
"""Log-only: where the scheduler waits inside the unified cache.

Why: the prefill's scheduler spends 370 to 480 ms per batch in get_next_batch_to_run and
     the stage log does not say on what. The candidates all sit in the cache layer: an
     eviction that backs a victim up synchronously, a host load-back, the polls.
How: the cache's entry points are wrapped once; with SGLANG_CACHE_WAIT_DIAG=1 (read on the
     first call, in the serving process) the wrappers time them and print one line a
     minute per rank ("Cache wait diag over ..."). Times are inclusive:
     init_load_back contains the evictions it triggers, an eviction contains its
     synchronous backups, and a blocking writing_check (sync_wait) is, with the copy-ahead
     hooks, a wait on the ack queue (ack_wait), which those hooks also call directly: read
     ack_wait as the whole time blocked on device-to-host copies. "tokens:" gives the
     Full-KV tokens behind the copies (backup_sync, backup_async) and the load-backs, so a
     wait can be read as tokens per second; "stages ms:" the scheduler's own exclusive
     stage clock where the tree has one (scheduler_stage_metrics). "sync backups:" says
     why each victim backed up synchronously (backup_sync) had no window copy, as
     count / Full-KV tokens: past_window (the eviction went past the copy-ahead
     window's end, or the window was stale), larger_than_window (the node alone
     exceeds the window), window_copies_in_flight (the walk reached it but the copies
     not yet acked filled the window), no_copy_ahead, other (the walk reached it and
     queued no copy: no host room, a stale SWA window, or only component state was
     missing). Read from host-side tree and window state only. Nothing else changes.
     "evictions that waited more than once:" counts the evictions (one _evict call:
     one set of walks) in which more than one ack wait finished a copy, and those
     waits: victims backed up one after another, which a single wait could have
     covered. "batched window backups:" (SGLANG_TPU_HICACHE_EVICT_BATCH_WINDOW_BACKUPS)
     counts the evictions that issued their window victims' copies together and
     waited once, the copies, and how many of those evictions had several victims.
     A second line, "Load-back wait diag over ...", on attention rank 0 only, times a
     host load-back directly, per part, as count / ms / Full-KV tokens loaded by the
     calls that paid the part. A load-back runs from the prefill budget's
     prepare_load_back (if the budget has one) to the end of init_load_back:
       prepare, load              the two calls, inclusive;
       <phase>_room               making room: the outermost eviction inside the phase,
                                  including its waits;
       <phase>_room_ack           of that, blocked on device-to-host backup acks;
       <phase>_room_sync          of that, the KV free fence's device sync (the wait
                                  for the forwards in flight);
       <phase>_alloc_sync         the fence's device sync outside an eviction: an
                                  allocation of copy targets short of free pages that
                                  waits for the running forward to release held ones.
     and the host-to-device copies themselves (TpuDMAHybridCacheController
     .start_loading): h2d_issue (the call: slot backpressure, a state-slot wait, the
     engine call), h2d_issue_to_ack (from the issue to the first poll or wait that
     saw the copy done, an upper bound on the copy), h2d_blocked (time some caller
     was blocked in synchronize() on the copy: the forward's wait before it launches).
     The copy's event is replaced by a timing proxy only while the diag is on.
     AROUND UnifiedRadixCache.evict / _evict / init_load_back / load_back /
     loading_check / check_hicache_events / writing_check(write_back=True) /
     backup_node_for_write_back and WriteBackCopyAhead.wait_for_acks / refill /
     _keep_copied / copy_before_window_eviction; for the load-back
     line also AROUND PrefillBudget.prepare_load_back (and subclasses), the cache's
     eviction entry points, KVFreeFence.wait_for_in_flight and
     TpuDMAHybridCacheController.start_loading. Installed after the copy-ahead hooks,
     so the timers see the functions that run.
Remove when: the wait has a breakdown in the stage log itself.
"""

from __future__ import annotations

import logging
import os
import time

logger = logging.getLogger(__name__)

_INTERVAL_S = 60.0
_NAMES = (
    "evict",
    "sync_wait",
    "ack_wait",
    "backup_for_write_back",
    "init_load_back",
    "load_back",
    "loading_check",
    "check_events",
)


class _Stats:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.count = {n: 0 for n in _NAMES}
        self.seconds = {n: 0.0 for n in _NAMES}
        self.tokens = {}
        self.stages = {}
        # reason -> [victims, Full-KV tokens] of synchronous write_back backups
        self.sync_reasons = {}
        # Evictions in which more than one ack wait finished a copy; those waits.
        self.serial_evictions = 0
        self.serial_waits = 0
        # Evictions that issued their window victims' copies together and waited
        # once; the copies; the evictions with more than one copy.
        self.batched_evictions = 0
        self.batched_backups = 0
        self.batched_several = 0
        self.since = time.monotonic()

    def add_sync_reason(self, reason: str, tokens: int) -> None:
        entry = self.sync_reasons.setdefault(reason, [0, 0])
        entry[0] += 1
        entry[1] += tokens

    def add_stage(self, stage: str, ns: int) -> None:
        self.stages[stage] = self.stages.get(stage, 0) + ns

    def add_tokens(self, name: str, tokens: int) -> None:
        self.tokens[name] = self.tokens.get(name, 0) + tokens

    def add(self, name: str, seconds: float) -> None:
        self.count[name] = self.count.get(name, 0) + 1
        self.seconds[name] = self.seconds.get(name, 0.0) + seconds

    def maybe_log(self) -> None:
        now = time.monotonic()
        span = now - self.since
        if span < _INTERVAL_S:
            return
        logger.info(
            "Cache wait diag over %.0fs: %s; tokens: %s; stages ms: %s; "
            "sync backups: %s; evictions that waited more than once: %d / %d "
            "waits; batched window backups: %d evictions / %d copies, %d for "
            "several victims",
            span,
            ", ".join(
                "%s %d / %.0f ms" % (n, self.count[n], self.seconds[n] * 1e3)
                for n in self.count
            ),
            ", ".join("%s %d" % kv for kv in self.tokens.items()) or "-",
            ", ".join("%s %.0f" % (k, v / 1e6) for k, v in self.stages.items()) or "-",
            ", ".join(
                "%s %d / %d tok" % (reason, count, tokens)
                for reason, (count, tokens) in sorted(self.sync_reasons.items())
            )
            or "-",
            self.serial_evictions,
            self.serial_waits,
            self.batched_evictions,
            self.batched_backups,
            self.batched_several,
        )
        self.reset()


_LB_PHASES = ("prepare", "load")
_LB_SPANS = ("room", "room_ack", "room_sync", "alloc_sync")
_LB_H2D = ("h2d_issue", "h2d_issue_to_ack", "h2d_blocked")
_LB_PARTS = (
    tuple(
        name
        for phase in _LB_PHASES
        for name in (phase, *("%s_%s" % (phase, span) for span in _LB_SPANS))
    )
    + _LB_H2D
)


class _LoadBackParts:
    """Per-part wait of host load-backs since the last line.

    One load-back is open at a time: ``begin_phase("prepare")`` (or "load" with no
    prepare before it) opens it and the end of the "load" phase closes it with the
    Full-KV tokens it loaded. A prepare that admission then abandons is closed with
    0 tokens when the next one opens."""

    def __init__(self) -> None:
        self.reset()
        # The open load-back: part -> seconds; None when none is open.
        self._call = None
        self._phase = None
        # Nesting of eviction entry points, ack waits and device syncs in the phase.
        self._depth = {"room": 0, "ack": 0, "sync": 0}

    def reset(self) -> None:
        self.calls = 0
        self.loads = 0
        self.tokens = 0
        self.count = {p: 0 for p in _LB_PARTS}
        self.seconds = {p: 0.0 for p in _LB_PARTS}
        self.part_tokens = {p: 0 for p in _LB_PARTS}
        self.since = time.monotonic()

    @property
    def phase(self):
        return self._phase

    def begin_phase(self, phase: str) -> None:
        if self._call is not None and (phase == "prepare" or "load" in self._call):
            self._close(0)
        if self._call is None:
            self._call = {}
        self._phase = phase
        for kind in self._depth:
            self._depth[kind] = 0

    def end_phase(self, phase: str, seconds: float, tokens=None) -> None:
        if self._call is None:
            return
        self._call[phase] = self._call.get(phase, 0.0) + seconds
        self._phase = None
        if phase == "load":
            self._close(tokens or 0)

    def _close(self, tokens: int) -> None:
        call, self._call = self._call, None
        self._phase = None
        self.calls += 1
        if tokens > 0:
            self.loads += 1
            self.tokens += tokens
        for part, seconds in call.items():
            self.count[part] += 1
            self.seconds[part] += seconds
            self.part_tokens[part] += tokens

    def enter(self, kind: str):
        """Start of an eviction ("room"), ack wait ("ack") or device sync ("sync"):
        None outside a phase; inside one, the part to charge, or "" when the span is
        nested in one of its kind or is not part of the load-back's wait."""
        if self._phase is None:
            return None
        self._depth[kind] += 1
        if self._depth[kind] != 1:
            return ""
        in_room = self._depth["room"] > 0
        if kind == "room":
            span = "room"
        elif kind == "ack":
            # Outside an eviction a backup wait is not the load-back making room.
            span = "room_ack" if in_room else ""
        else:
            span = "room_sync" if in_room else "alloc_sync"
        return "%s_%s" % (self._phase, span) if span else ""

    def leave(self, kind: str, part, seconds: float) -> None:
        """End of a span ``enter`` returned ``part`` for."""
        if part is None:
            return
        if self._depth[kind] > 0:
            self._depth[kind] -= 1
        if part and self._call is not None:
            self._call[part] = self._call.get(part, 0.0) + seconds

    def add_h2d(self, part: str, seconds: float, tokens: int = 0) -> None:
        self.count[part] += 1
        self.seconds[part] += seconds
        self.part_tokens[part] += tokens

    def maybe_log(self) -> None:
        now = time.monotonic()
        span = now - self.since
        if span < _INTERVAL_S:
            return
        if _is_log_rank():
            logger.info(
                "Load-back wait diag over %.0fs: load-backs %d, loaded %d / %d tok; "
                "part count / ms / tok: %s",
                span,
                self.calls,
                self.loads,
                self.tokens,
                ", ".join(
                    "%s %d / %.0f / %d"
                    % (p, self.count[p], self.seconds[p] * 1e3, self.part_tokens[p])
                    for p in _LB_PARTS
                    if self.count[p]
                )
                or "-",
            )
        self.reset()


class _TimedLoadEvent:
    """A host-to-device copy's completion event that reports when it was first seen
    done and how long callers blocked on it. Everything else is the event's own."""

    def __init__(self, event, tokens: int) -> None:
        self._event = event
        self._tokens = tokens
        self._issued = time.perf_counter()
        self._seen_done = False

    def _mark_done(self) -> None:
        if not self._seen_done:
            self._seen_done = True
            _LB.add_h2d(
                "h2d_issue_to_ack", time.perf_counter() - self._issued, self._tokens
            )

    def query(self) -> bool:
        done = self._event.query()
        if done:
            self._mark_done()
        return done

    def synchronize(self) -> None:
        if self._seen_done:
            return self._event.synchronize()
        start = time.perf_counter()
        try:
            self._event.synchronize()
        finally:
            _LB.add_h2d("h2d_blocked", time.perf_counter() - start, self._tokens)
        self._mark_done()

    def __getattr__(self, name):
        return getattr(self._event, name)


_LOG_RANK = None


def _is_log_rank() -> bool:
    """Attention TP/DP/CP rank 0; every rank when the layout is not readable."""
    global _LOG_RANK
    if _LOG_RANK is None:
        try:
            from sglang.srt.runtime_context import get_parallel

            parallel = get_parallel()
            _LOG_RANK = (
                parallel.attn_tp_rank == 0
                and parallel.attn_dp_rank == 0
                and parallel.attn_cp_rank == 0
            )
        except Exception:  # log-only
            _LOG_RANK = True
    return _LOG_RANK


def logs_on_this_rank() -> bool:
    """Whether the diag is on and this rank prints its once-per-engine lines."""
    return _enabled() and _is_log_rank()


_STATS = _Stats()
# Ack waits that finished at least one copy, since the process started (never
# reset: an eviction reads it before and after).
_ACK_WAITS_FINISHED = [0]
_LB = _LoadBackParts()
_LB_SHARED_INSTALLED = False
_ENABLED = None


def _enabled() -> bool:
    # Read on first use, in the process that serves: the patches can be installed before
    # the engine's own environment is in place.
    global _ENABLED
    if _ENABLED is None:
        _ENABLED = os.environ.get("SGLANG_CACHE_WAIT_DIAG") == "1"
        if _ENABLED:
            _STATS.reset()
            _LB.reset()
            logger.info("Cache wait diag on: one line a minute per rank.")
    return _ENABLED


# Node ids the copy-ahead walks reached on the last refill, and of those the ones
# left without a copy, with why. Filled only while the diag is on.
_WINDOW_SEEN: set = set()
_WINDOW_SKIPPED: dict = {}


def _note_window_victim(copy_ahead, node, swa: bool) -> None:
    """After ``_keep_copied``: remember that the walk reached ``node`` and, if it
    still has no host copy and none in flight, whether the window was full."""
    from sglang.srt.mem_cache.unified_cache.components import BASE_COMPONENT_TYPE

    _WINDOW_SEEN.add(node.id)
    if node.backuped or node.id in copy_ahead._pending:
        return
    tokens = len(node.component_data[BASE_COMPONENT_TYPE].value)
    full = copy_ahead._inflight(swa=swa) + tokens > copy_ahead._caps[swa]
    _WINDOW_SKIPPED[node.id] = "window_copies_in_flight" if full else "other"


def _count_sync_backup_reasons(cache, action) -> None:
    """Before a synchronous write_back backup: one count per victim it copies."""
    from sglang.srt.mem_cache.unified_cache.components import BASE_COMPONENT_TYPE

    copy_ahead = getattr(cache, "_write_back_copy_ahead", None)
    core = cache.tree_core
    for node_id in action.node_ids:
        node = core.node_by_id(node_id)
        value = node.component_data[BASE_COMPONENT_TYPE].value
        if value is None or (
            node.backuped and not core.needs_incremental_component_backup(node_id)
        ):
            continue
        tokens = len(value)
        if copy_ahead is None:
            reason = "no_copy_ahead"
        elif node_id in _WINDOW_SKIPPED:
            reason = _WINDOW_SKIPPED[node_id]
        elif node_id in _WINDOW_SEEN:
            reason = "other"
        elif tokens > copy_ahead._caps[False]:
            reason = "larger_than_window"
        else:
            reason = "past_window"
        _STATS.add_sync_reason(reason, tokens)


def _timed(name: str, fn, *, only_if=None, tokens_of=None):
    def wrapper(*args, **kwargs):
        if not _enabled() or (only_if is not None and not only_if(*args, **kwargs)):
            return fn(*args, **kwargs)
        start = time.perf_counter()
        result = None
        try:
            result = fn(*args, **kwargs)
            return result
        finally:
            _STATS.add(name, time.perf_counter() - start)
            if tokens_of is not None:
                try:
                    _STATS.add_tokens(name, int(tokens_of(result)))
                except Exception:  # log-only
                    pass
            _STATS.maybe_log()

    wrapper.__wrapped__ = fn
    return wrapper


def _lb_phase(phase: str, fn, *, tokens_of=None):
    """A phase of a host load-back: the budget's prepare_load_back or the cache's
    init_load_back."""

    def wrapper(*args, **kwargs):
        # Nested (a subclass calling its parent's prepare): the outer call is timed.
        if not _enabled() or _LB.phase is not None:
            return fn(*args, **kwargs)
        _LB.begin_phase(phase)
        start = time.perf_counter()
        result = None
        try:
            result = fn(*args, **kwargs)
            return result
        finally:
            tokens = 0
            if tokens_of is not None:
                try:
                    tokens = int(tokens_of(result))
                except Exception:  # log-only
                    tokens = 0
            _LB.end_phase(phase, time.perf_counter() - start, tokens)
            _LB.maybe_log()

    wrapper.__wrapped__ = fn
    return wrapper


def _lb_span(kind: str, fn, *, only_if=None):
    """An eviction, ack wait or device sync: charged to the load-back phase it runs
    in, if any."""

    def wrapper(*args, **kwargs):
        if (
            not _enabled()
            or _LB.phase is None
            or (only_if is not None and not only_if(*args, **kwargs))
        ):
            return fn(*args, **kwargs)
        part = _LB.enter(kind)
        start = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            _LB.leave(kind, part, time.perf_counter() - start)

    wrapper.__wrapped__ = fn
    return wrapper


def _wrap_prepare_load_back(budget_cls) -> None:
    """Time ``prepare_load_back`` where ``budget_cls`` or a subclass defines it."""
    seen = set()
    stack = [budget_cls]
    while stack:
        cls = stack.pop()
        if cls in seen:
            continue
        seen.add(cls)
        stack.extend(cls.__subclasses__())
        fn = cls.__dict__.get("prepare_load_back")
        if fn is None or getattr(fn, "_cache_wait_diag", False):
            continue
        wrapped = _lb_phase("prepare", fn)
        wrapped._cache_wait_diag = True
        cls.prepare_load_back = wrapped


def _install_load_back_parts(cache_cls) -> None:
    # The load itself; the tokens are the device indices of a load that was committed.
    cache_cls.init_load_back = _lb_phase(
        "load",
        cache_cls.init_load_back,
        tokens_of=lambda r: 0 if r is None else r[0],
    )
    # Making room: every eviction entry point; the outermost one in a phase is timed.
    for name in (
        "evict",
        "evict_for_alloc",
        "evict_until",
        "evict_pool_shortfalls",
        "reclaim",
        "reclaim_jointly",
        "evict_host",
    ):
        if hasattr(cache_cls, name):
            setattr(cache_cls, name, _lb_span("room", getattr(cache_cls, name)))

    def _is_write_back(self, write_back=False, finish_count=None):
        return bool(write_back)

    cache_cls.writing_check = _lb_span(
        "ack", cache_cls.writing_check, only_if=_is_write_back
    )

    # The rest wraps classes shared by every cache class: once per process.
    global _LB_SHARED_INSTALLED
    if _LB_SHARED_INSTALLED:
        return
    _LB_SHARED_INSTALLED = True

    from sglang_tpu.hicache_write_back_copy_ahead import WriteBackCopyAhead
    from sglang_tpu.kv_free_fence import KVFreeFence

    WriteBackCopyAhead.wait_for_acks = _lb_span("ack", WriteBackCopyAhead.wait_for_acks)
    KVFreeFence.wait_for_in_flight = _lb_span("sync", KVFreeFence.wait_for_in_flight)

    # Room made before init_load_back: the prefill budget's prepare_load_back. The
    # TPU unified pool builds its budget class on first use.
    try:
        from sglang.srt.mem_cache.prefill_budget import PrefillBudget

        _wrap_prepare_load_back(PrefillBudget)
    except Exception:  # log-only
        logger.info("Cache wait diag: prepare_load_back is not timed.", exc_info=True)
    try:
        from sglang_tpu import unified_kv_pool

        orig_budget_cls = unified_kv_pool._shared_swa_prefill_budget_cls

        def _shared_swa_prefill_budget_cls():
            cls = orig_budget_cls()
            _wrap_prepare_load_back(cls)
            return cls

        unified_kv_pool._shared_swa_prefill_budget_cls = _shared_swa_prefill_budget_cls
    except Exception:  # log-only
        logger.info(
            "Cache wait diag: the unified pool's prepare_load_back is not timed.",
            exc_info=True,
        )

    # The host-to-device copy: issue, issue to ack, and time blocked on it.
    from sglang_tpu.tpu_dma_hybrid_cache_controller import TpuDMAHybridCacheController

    orig_start_loading = TpuDMAHybridCacheController.start_loading

    def start_loading(self):
        if not _enabled():
            return orig_start_loading(self)
        queued = len(self.ack_load_queue)
        start = time.perf_counter()
        producer_id = orig_start_loading(self)
        elapsed = time.perf_counter() - start
        try:
            if producer_id >= 0 and len(self.ack_load_queue) == queued + 1:
                ack = self.ack_load_queue[-1]
                _LB.add_h2d("h2d_issue", elapsed, ack.num_tokens)
                timed = _TimedLoadEvent(ack.finish_event, ack.num_tokens)
                events = self.layer_done_counter.events
                if events[producer_id] is ack.finish_event:
                    events[producer_id] = timed
                self.ack_load_queue[-1] = ack._replace(finish_event=timed)
            _LB.maybe_log()
        except Exception:  # log-only
            pass
        return producer_id

    TpuDMAHybridCacheController.start_loading = start_loading


def install(cache_cls=None) -> None:
    if cache_cls is None:
        from sglang.srt.mem_cache.unified_radix_cache import (
            UnifiedRadixCache as cache_cls,
        )
    if getattr(cache_cls, "_cache_wait_diag", False):
        return
    cache_cls._cache_wait_diag = True
    cache_cls.evict = _timed("evict", cache_cls.evict)
    # tokens brought back: the device indices of a load that was committed
    cache_cls.init_load_back = _timed(
        "init_load_back",
        cache_cls.init_load_back,
        tokens_of=lambda r: 0 if r is None else r[0],
    )
    cache_cls.load_back = _timed("load_back", cache_cls.load_back)
    cache_cls.loading_check = _timed("loading_check", cache_cls.loading_check)
    cache_cls.backup_node_for_write_back = _timed(
        "backup_for_write_back", cache_cls.backup_node_for_write_back
    )

    # Entry points only some trees have (eviction by demand); nested in the ones above.
    for extra in (
        "evict_for_alloc",
        "evict_pool_shortfalls",
        "evict_until",
        "evict_host",
    ):
        if hasattr(cache_cls, extra):
            setattr(cache_cls, extra, _timed(extra, getattr(cache_cls, extra)))

    # the copies themselves, with the Full-KV tokens each one queued: a synchronous
    # write_back copy of an eviction victim, or an asynchronous one (window, write-through)
    orig_backup = cache_cls._execute_and_commit_kv_backup
    sync_backup = _timed("backup_sync", orig_backup, tokens_of=lambda r: r or 0)
    async_backup = _timed("backup_async", orig_backup, tokens_of=lambda r: r or 0)

    def _execute_and_commit_kv_backup(self, action, write_back=False):
        if write_back and _enabled():
            try:
                _count_sync_backup_reasons(self, action)
            except Exception:  # log-only
                pass
        return (sync_backup if write_back else async_backup)(self, action, write_back)

    cache_cls._execute_and_commit_kv_backup = _execute_and_commit_kv_backup

    def _is_write_back(self, write_back=False, finish_count=None):
        return bool(write_back)

    cache_cls.writing_check = _timed(
        "sync_wait", cache_cls.writing_check, only_if=_is_write_back
    )
    orig_check = cache_cls.check_hicache_events

    cache_cls.check_hicache_events = _timed("check_events", orig_check)

    # The scheduler's own exclusive stage clock (drained for metrics on the stats rank):
    # the same totals in the log, so the cache timers can be read against the stage
    # they sit in. Only trees that have the recorder.
    try:
        from sglang.srt.observability.scheduler_stage_metrics import (
            SchedulerStageMetricsRecorder,
        )
    except Exception:
        SchedulerStageMetricsRecorder = None
    if SchedulerStageMetricsRecorder is not None:
        orig_drain = SchedulerStageMetricsRecorder.drain

        def drain(self, wall_ns):
            out = orig_drain(self, wall_ns)
            if out and _enabled():
                for (stage, _overlap), ns in out.items():
                    _STATS.add_stage(stage, ns)
                _STATS.maybe_log()
            return out

        SchedulerStageMetricsRecorder.drain = drain

    from sglang_tpu.hicache_write_back_copy_ahead import WriteBackCopyAhead

    orig_wait_for_acks = WriteBackCopyAhead.wait_for_acks
    timed_wait_for_acks = _timed("ack_wait", orig_wait_for_acks)

    def wait_for_acks(self, *args, **kwargs):
        if not _enabled():
            return orig_wait_for_acks(self, *args, **kwargs)
        ongoing = len(self._cache.ongoing_write_through)
        try:
            return timed_wait_for_acks(self, *args, **kwargs)
        finally:
            if len(self._cache.ongoing_write_through) < ongoing:
                _ACK_WAITS_FINISHED[0] += 1

    WriteBackCopyAhead.wait_for_acks = wait_for_acks

    # One eviction (one set of walks): how many of its ack waits finished a copy.
    orig_inner_evict = cache_cls._evict

    def _evict(self, params, **kwargs):
        if not _enabled():
            return orig_inner_evict(self, params, **kwargs)
        before = _ACK_WAITS_FINISHED[0]
        try:
            return orig_inner_evict(self, params, **kwargs)
        finally:
            waits = _ACK_WAITS_FINISHED[0] - before
            if waits > 1:
                _STATS.serial_evictions += 1
                _STATS.serial_waits += waits

    cache_cls._evict = _evict

    orig_copy_before = WriteBackCopyAhead.copy_before_window_eviction

    def copy_before_window_eviction(self, swa_tokens):
        issued = orig_copy_before(self, swa_tokens)
        if issued and _enabled():
            _STATS.batched_evictions += 1
            _STATS.batched_backups += len(issued)
            _STATS.batched_several += len(issued) > 1
        return issued

    WriteBackCopyAhead.copy_before_window_eviction = copy_before_window_eviction

    # Which victims the window walks reached, for the synchronous backups' reasons.
    orig_refill = WriteBackCopyAhead.refill
    orig_keep_copied = WriteBackCopyAhead._keep_copied

    def refill(self):
        if _enabled():
            _WINDOW_SEEN.clear()
            _WINDOW_SKIPPED.clear()
        return orig_refill(self)

    def _keep_copied(self, node, *, swa, **kwargs):
        # Later keyword arguments of the wrapped method pass through unchanged.
        orig_keep_copied(self, node, swa=swa, **kwargs)
        if _enabled():
            try:
                _note_window_victim(self, node, swa)
            except Exception:  # log-only
                pass

    WriteBackCopyAhead.refill = refill
    WriteBackCopyAhead._keep_copied = _keep_copied

    # Last: the load-back parts sit outside the timers above.
    _install_load_back_parts(cache_cls)
