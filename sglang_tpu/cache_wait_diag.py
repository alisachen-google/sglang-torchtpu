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
     AROUND UnifiedRadixCache.evict / init_load_back / load_back / loading_check /
     check_hicache_events / writing_check(write_back=True) / backup_node_for_write_back
     and WriteBackCopyAhead.wait_for_acks / refill / _keep_copied. Installed after the copy-ahead hooks, so the
     timers see the functions that run.
Remove when: the wait has a breakdown in the stage log itself.
"""

from __future__ import annotations

import logging
import os
import threading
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
            "sync backups: %s",
            span,
            ", ".join(
                "%s %d / %.0f ms" % (n, self.count[n], self.seconds[n] * 1e3)
                for n in self.count
            ),
            ", ".join("%s %d" % kv for kv in self.tokens.items()) or "-",
            ", ".join("%s %.0f" % (k, v / 1e6) for k, v in self.stages.items())
            or "-",
            ", ".join(
                "%s %d / %d tok" % (reason, count, tokens)
                for reason, (count, tokens) in sorted(self.sync_reasons.items())
            )
            or "-",
        )
        self.reset()


_STATS = _Stats()
_ENABLED = None


def _enabled() -> bool:
    # Read on first use, in the process that serves: the patches can be installed before
    # the engine's own environment is in place.
    global _ENABLED
    if _ENABLED is None:
        _ENABLED = os.environ.get("SGLANG_CACHE_WAIT_DIAG") == "1"
        if _ENABLED:
            _STATS.reset()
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


# Spans at least this long are logged one by one ("Sched span <name> <wall-clock
# start, s> <ms>"), to lay the scheduler's waits over the device's program log.
_SPAN_MIN_S = 0.03


def _log_span(name: str, elapsed: float, always: bool = False) -> None:
    if always or elapsed >= _SPAN_MIN_S:
        logger.info(
            "Cache wait diag: Sched span %s %.3f %.1f", name, time.time() - elapsed, elapsed * 1e3
        )


def _span_only(name: str, fn, *, always: bool = False):
    def wrapper(*args, **kwargs):
        if not _enabled():
            return fn(*args, **kwargs)
        start = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            _log_span(name, time.perf_counter() - start, always)

    wrapper.__wrapped__ = fn
    return wrapper


# Last logged (work waiting, last batch formation came back empty) of this rank.
_SCHED_STATE = [None, None]


def _note_sched_state(scheduler, formed=None) -> None:
    """One "Sched state" line whenever the scheduler's work state changes:
    work=1 while a request is in the waiting queue or mid-chunk; empty=1 from a
    batch formation that returned no batch with work waiting until the next one
    that returns a batch. With the span lines this says, for any moment, whether
    the scheduler had work, and whether it was refused a batch or busy."""
    try:
        queued = len(scheduler.waiting_queue)
        work = queued > 0 or scheduler.chunked_req is not None
    except Exception:  # log-only
        return
    empty = _SCHED_STATE[1] if formed is None else (work and not formed)
    if not work:
        empty = False
    if work != _SCHED_STATE[0] or empty != _SCHED_STATE[1]:
        _SCHED_STATE[0], _SCHED_STATE[1] = work, empty
        logger.info(
            "Cache wait diag: Sched state %.3f work=%d empty=%d queue=%d",
            time.time(),
            work,
            bool(empty),
            queued,
        )


def _install_scheduler_state_lines(scheduler_cls) -> None:
    orig_next = scheduler_cls.get_next_disagg_prefill_batch_to_run
    orig_ready = scheduler_cls.is_disagg_prefill_batch_result_ready
    orig_ingest = scheduler_cls.ingest_requests

    def get_next_disagg_prefill_batch_to_run(self, *args, **kwargs):
        plan = orig_next(self, *args, **kwargs)
        if _enabled():
            _note_sched_state(self, formed=bool(plan.batch_to_run))
        return plan

    def is_disagg_prefill_batch_result_ready(self, *args, **kwargs):
        if _enabled():
            _note_sched_state(self)
        return orig_ready(self, *args, **kwargs)

    def ingest_requests(self, *args, **kwargs):
        out = orig_ingest(self, *args, **kwargs)
        if _enabled():
            _note_sched_state(self)
        return out

    scheduler_cls.get_next_disagg_prefill_batch_to_run = (
        get_next_disagg_prefill_batch_to_run
    )
    scheduler_cls.is_disagg_prefill_batch_result_ready = (
        is_disagg_prefill_batch_result_ready
    )
    scheduler_cls.ingest_requests = ingest_requests


def _install_scheduler_spans() -> None:
    """Per call of the prefill scheduler's loop steps: a span line when it takes
    30 ms or more; every launch and every result, so each device forward has its
    host-side issue and collect times."""
    try:
        from sglang.srt.managers.scheduler import Scheduler
    except Exception:
        logger.warning("Cache wait diag: no scheduler spans", exc_info=True)
        return
    if getattr(Scheduler, "_cache_wait_diag_spans", False):
        return
    Scheduler._cache_wait_diag_spans = True
    _install_scheduler_state_lines(Scheduler)
    for name, always in (
        ("get_next_disagg_prefill_batch_to_run", False),
        ("run_batch", True),
        ("process_batch_result", True),
        ("ingest_requests", False),
        ("process_disagg_prefill_transfer_queue", False),
        ("_process_hicache_events", False),
        ("is_disagg_prefill_batch_result_ready", False),
    ):
        fn = getattr(Scheduler, name, None)
        if fn is not None:
            setattr(Scheduler, name, _span_only(name.lstrip("_"), fn, always=always))


def _timed(name: str, fn, *, only_if=None, tokens_of=None):
    def wrapper(*args, **kwargs):
        if not _enabled() or (
            only_if is not None and not only_if(*args, **kwargs)
        ):
            return fn(*args, **kwargs)
        start = time.perf_counter()
        result = None
        try:
            result = fn(*args, **kwargs)
            return result
        finally:
            elapsed = time.perf_counter() - start
            _STATS.add(name, elapsed)
            _log_span(name, elapsed)
            if tokens_of is not None:
                try:
                    _STATS.add_tokens(name, int(tokens_of(result)))
                except Exception:  # log-only
                    pass
            _STATS.maybe_log()

    wrapper.__wrapped__ = fn
    return wrapper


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
        tokens_of=lambda r: 0 if r is None else len(r[0]),
    )
    cache_cls.load_back = _timed("load_back", cache_cls.load_back)
    cache_cls.loading_check = _timed("loading_check", cache_cls.loading_check)
    cache_cls.backup_node_for_write_back = _timed(
        "backup_for_write_back", cache_cls.backup_node_for_write_back
    )

    # Entry points only some trees have (eviction by demand); nested in the ones above.
    for extra in ("evict_for_alloc", "evict_pool_shortfalls", "evict_until", "evict_host"):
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

    WriteBackCopyAhead.wait_for_acks = _timed(
        "ack_wait", WriteBackCopyAhead.wait_for_acks
    )

    # Which victims the window walks reached, for the synchronous backups' reasons.
    orig_refill = WriteBackCopyAhead.refill
    orig_keep_copied = WriteBackCopyAhead._keep_copied

    def refill(self):
        if _enabled():
            _WINDOW_SEEN.clear()
            _WINDOW_SKIPPED.clear()
        return orig_refill(self)

    def _keep_copied(self, node, *, swa):
        orig_keep_copied(self, node, swa=swa)
        if _enabled():
            try:
                _note_window_victim(self, node, swa)
            except Exception:  # log-only
                pass

    WriteBackCopyAhead.refill = refill
    WriteBackCopyAhead._keep_copied = _keep_copied

    _install_copy_worker_timers()
    _install_dma_timers()
    _install_scheduler_spans()


# Running copy tasks per worker name, for "did the other direction run too".
_COPY_LOCK = threading.Lock()
_COPY_RUNNING: dict = {}


def _copy_direction(worker_name: str) -> str:
    return "h2d" if worker_name.endswith("h2d") else "d2h"


def _install_copy_worker_timers() -> None:
    """Per copy task of the two KV copy workers: time queued behind the same
    direction's earlier tasks (<dir>_copy_queued), time running (<dir>_copy_run),
    and the part of the run during which the other direction ran too
    (<dir>_copy_run_overlapped). On the scheduler thread: the wait for the
    previous backup before the next may start (d2h_prev_wait) and the rest of
    start_writing, the inline gather (d2h_gather). Empty sentinel tasks are
    counted like any other."""
    try:
        from sglang_tpu.kv_copy_worker import TpuKvCopyWorker
    except Exception:
        return
    if getattr(TpuKvCopyWorker, "_cache_wait_diag", False):
        return
    TpuKvCopyWorker._cache_wait_diag = True
    orig_submit = TpuKvCopyWorker.submit

    def submit(self, fn, *args):
        if not _enabled():
            return orig_submit(self, fn, *args)
        name = self._thread.name
        direction = _copy_direction(name)
        queued_at = time.perf_counter()

        def timed_task(*task_args):
            start = time.perf_counter()
            with _COPY_LOCK:
                _COPY_RUNNING[name] = start
                other_start = next(
                    (t for n, t in _COPY_RUNNING.items() if n != name), None
                )
            try:
                return fn(*task_args)
            finally:
                end = time.perf_counter()
                with _COPY_LOCK:
                    _COPY_RUNNING.pop(name, None)
                    other_now = any(n != name for n in _COPY_RUNNING)
                    _STATS.add(direction + "_copy_queued", start - queued_at)
                    _STATS.add(direction + "_copy_run", end - start)
                    # Lower bound: the other direction ran at this task's start or
                    # still runs at its end.
                    if other_start is not None or other_now:
                        _STATS.add(direction + "_copy_run_overlapped", end - start)

        return orig_submit(self, timed_task, *args)

    TpuKvCopyWorker.submit = submit

    try:
        from sglang.srt.managers.cache_controller import TpuHiCacheController
    except Exception:
        return
    orig_start_writing = TpuHiCacheController.start_writing

    def start_writing(self):
        if not _enabled() or len(self.write_queue) == 0:
            return orig_start_writing(self)
        start = time.perf_counter()
        inflight = self._backup_inflight
        if inflight is not None:
            inflight.synchronize()
        waited = time.perf_counter()
        try:
            return orig_start_writing(self)
        finally:
            _STATS.add("d2h_prev_wait", waited - start)
            _STATS.add("d2h_gather", time.perf_counter() - waited)

    TpuHiCacheController.start_writing = start_writing


# In-flight engine copies (DMAs) per direction, for the raiden hybrid controller.
_DMA_INFLIGHT = {"h2d": set(), "d2h": set()}


class _TimedDmaEvent:
    """Completion event of one merged copy operation that reports, once seen done,
    how long the copy was in flight. The engine's events are only polled, so the
    true finish lies between the last poll that saw it running (<name>_lo) and the
    first that saw it done (<name>). ``shared`` says whether a copy of the other
    direction was in flight at any time in between."""

    def __init__(self, event, direction: str, tokens: int) -> None:
        self._event = event
        self._direction = direction
        self._tokens = tokens
        self._issued = time.perf_counter()
        self._last_running = self._issued
        self._done = False
        other = _DMA_INFLIGHT["d2h" if direction == "h2d" else "h2d"]
        self.shared = bool(other)
        for event_other in other:
            event_other.shared = True
        _DMA_INFLIGHT[direction].add(self)

    def _finish(self) -> None:
        if self._done:
            return
        self._done = True
        now = time.perf_counter()
        _DMA_INFLIGHT[self._direction].discard(self)
        name = "%s_dma_%s" % (self._direction, "shared" if self.shared else "alone")
        _STATS.add(name, now - self._issued)
        _STATS.add(name + "_lo", self._last_running - self._issued)
        _STATS.add_tokens(name, self._tokens)

    def query(self) -> bool:
        done = self._event.query()
        if done:
            self._finish()
        elif not self._done:
            self._last_running = time.perf_counter()
        return done

    def synchronize(self) -> None:
        self._event.synchronize()
        self._finish()


def _install_dma_timers() -> None:
    """Per merged copy operation of the TPU DMA hybrid controller (the one the
    unified cache uses): the time to issue it on the scheduler thread
    (<dir>_dma_issue) and the time in flight with its tokens, split by whether the
    other direction was copying too (<dir>_dma_alone, <dir>_dma_shared; "tokens:"
    carries the same names, so each reads as tokens per second)."""
    try:
        from sglang_tpu.tpu_dma_hicache import CombinedFutureEvent
        from sglang_tpu.tpu_dma_hybrid_cache_controller import (
            TpuDMAHybridCacheController,
        )
    except Exception:
        return
    if getattr(TpuDMAHybridCacheController, "_cache_wait_diag", False):
        return
    TpuDMAHybridCacheController._cache_wait_diag = True
    orig_issue = TpuDMAHybridCacheController._issue_pool_dmas

    def _issue_pool_dmas(self, op, load):
        if not _enabled():
            return orig_issue(self, op, load)
        direction = "h2d" if load else "d2h"
        start = time.perf_counter()
        events = orig_issue(self, op, load)
        _STATS.add(direction + "_dma_issue", time.perf_counter() - start)
        return [
            _TimedDmaEvent(
                CombinedFutureEvent(events), direction, len(op.device_indices)
            )
        ]

    TpuDMAHybridCacheController._issue_pool_dmas = _issue_pool_dmas
