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
     stage clock where the tree has one (scheduler_stage_metrics). Nothing else changes.
     AROUND UnifiedRadixCache.evict / init_load_back / load_back / loading_check /
     check_hicache_events / writing_check(write_back=True) / backup_node_for_write_back
     and WriteBackCopyAhead.wait_for_acks. Installed after the copy-ahead hooks, so the
     timers see the functions that run.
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
        self.since = time.monotonic()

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
            "Cache wait diag over %.0fs: %s; tokens: %s; stages ms: %s",
            span,
            ", ".join(
                "%s %d / %.0f ms" % (n, self.count[n], self.seconds[n] * 1e3)
                for n in self.count
            ),
            ", ".join("%s %d" % kv for kv in self.tokens.items()) or "-",
            ", ".join("%s %.0f" % (k, v / 1e6) for k, v in self.stages.items())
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
            _STATS.add(name, time.perf_counter() - start)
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
