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
     wait can be read as tokens per second. "Cache DMA queued" counts merged
     operations submitted to the hybrid controller, their per-pool token counts
     and estimated payload bytes (including draft sidecars). A write may still
     be behind a fence. These are logical counts, not wire traffic or completion
     timestamps. Tokens for sidecars using another pool's indices are included
     in bytes only.
     "stages ms:" the scheduler's own exclusive
     stage clock where the tree has one (scheduler_stage_metrics). "sync backups:" says
     why each victim backed up synchronously (backup_sync) had no window copy, as
     count / Full-KV tokens: past_window (the eviction went past the copy-ahead
     window's end, or the window was stale), larger_than_window (the node alone
     exceeds the window), window_copies_in_flight (the walk reached it but the copies
     not yet acked filled the window), no_copy_ahead, other (the walk reached it and
     queued no copy: no host room, a stale SWA window, or only component state was
     missing). Read from host-side tree and window state only. Nothing else changes.
     Count reclaimed FULL host duplicates by device leaf status at release.
     Match later backup commits by node, device-index identity and length.
     The disjoint time buckets describe delay from reclaim to rewrite.
     AFTER UnifiedTreeCore._release_full_host_duplicate / commit_backup.
     AROUND UnifiedRadixCache.evict / init_load_back / load_back / loading_check /
     check_hicache_events / writing_check(write_back=True) / backup_node_for_write_back
     and WriteBackCopyAhead.wait_for_acks / refill / _keep_copied. Installed after the copy-ahead hooks, so the
     timers see the functions that run.
Remove when: the wait has a breakdown in the stage log itself.
"""

from __future__ import annotations

import functools
import logging
import os
import time
import weakref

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
        self.dma: dict[str, int] = {}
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
        if self.dma:
            logger.info(
                "Cache DMA queued over %.0fs: %s",
                span,
                " ".join(f"{k}={v}" for k, v in sorted(self.dma.items())),
            )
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


def record_dma(direction: str, ack) -> None:
    """Count a merged submission using existing metadata, without a device sync."""
    if not _enabled():
        return
    counts = _STATS.dma

    def add(field: str, amount: int):
        key = f"{direction}_{field}"
        counts[key] = counts.get(key, 0) + amount

    add("ops", 1)
    add("bytes", ack.num_bytes)
    for name, tokens in (ack.num_tokens_by_pool or {}).items():
        add(f"tokens_{name}", tokens)


def _loaded_tokens(result) -> int:
    """The unified cache returns a count. Older caches returned token indices."""
    if result is None:
        return 0
    count = result[0]
    return count if isinstance(count, int) else len(count)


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


def _observe_host_eviction(evict):
    """Attribute both sides of an atomic host eviction to its trigger.

    A window victim can drop a much longer FULL prefix. Count component
    tokens separately. The tracker already accounts for leaf rounding and
    cascading removals. No traversal, synchronization or additional locks.
    """
    from sglang.srt.mem_cache.unified_cache.components import (
        BASE_COMPONENT_TYPE,
        SWAComponent,
    )

    if getattr(evict, "_tpu_host_eviction_diag", False):
        return evict

    @functools.wraps(evict)
    def observe(core, component_type, num_tokens):
        result = evict(core, component_type, num_tokens)
        if _enabled():
            try:
                components = core.components_by_type
                if component_type == BASE_COMPONENT_TYPE:
                    trigger = "full"
                elif isinstance(components.get(component_type), SWAComponent):
                    trigger = "window"
                else:
                    return result
                full = result.tracker.get(BASE_COMPONENT_TYPE, 0)
                window = sum(
                    freed
                    for slot, freed in result.tracker.items()
                    if isinstance(components.get(slot), SWAComponent)
                )
                _STATS.add_tokens(f"host_{trigger}_asked", num_tokens)
                _STATS.add_tokens(f"host_{trigger}_freed_full", full)
                _STATS.add_tokens(f"host_{trigger}_freed_window", window)
            except Exception:  # a diagnostic cannot invalidate a completed eviction
                pass
        return result

    observe._tpu_host_eviction_diag = True
    return observe


def _install_reclaim_diag(core_cls) -> None:
    """Count FULL host duplicates and exact device-to-host rewrites.

    Keep weak references only. A split can change the extent or replace the
    device indices. Omit that ambiguous case instead of charging a new path
    for an old reclaim. A commit marks logical traffic, not a completed DMA.
    """
    from sglang.srt.mem_cache.unified_cache.components import BASE_COMPONENT_TYPE

    if getattr(core_cls, "_tpu_reclaim_diag", False):
        return
    release = getattr(core_cls, "_release_full_host_duplicate", None)
    commit = getattr(core_cls, "commit_backup", None)
    if release is None or commit is None:
        return

    reclaimed = weakref.WeakKeyDictionary()

    @functools.wraps(release)
    def observe_release(core, node, *args, **kwargs):
        result = release(core, node, *args, **kwargs)
        if _enabled():
            try:
                data = node.component_data[BASE_COMPONENT_TYPE]
                if data.host_value is None and data.value is not None:
                    tokens = len(data.value)
                    kind = "leaf" if node in core.evictable_device_leaves else "other"
                    reclaimed[node] = (
                        weakref.ref(data.value),
                        tokens,
                        kind,
                        time.monotonic(),
                    )
                    _STATS.add_tokens(f"reclaim_{kind}", tokens)
            except Exception:  # a diagnostic must never affect a completed free
                pass
        return result

    @functools.wraps(commit)
    def observe_commit(core, node_id, host_indices, *args, **kwargs):
        result = commit(core, node_id, host_indices, *args, **kwargs)
        if _enabled():
            try:
                tokens = len(host_indices)
                if tokens:
                    node = core.node_by_id(node_id)
                    prior = reclaimed.pop(node, None)
                    if prior is not None:
                        ref, size, kind, start = prior
                        value = node.component_data[BASE_COMPONENT_TYPE].value
                        if value is not None and value is ref() and size == tokens:
                            _STATS.add_tokens(f"rewrite_{kind}", tokens)
                            age = time.monotonic() - start
                            bucket = (
                                "lt1s" if age < 1 else "1to10s" if age < 10 else "ge10s"
                            )
                            _STATS.add_tokens(f"rewrite_{bucket}", tokens)
            except Exception:  # log only
                pass
        return result

    core_cls._release_full_host_duplicate = observe_release
    core_cls.commit_backup = observe_commit
    core_cls._tpu_reclaim_diag = True


def install(cache_cls=None) -> None:
    if cache_cls is None:
        from sglang.srt.mem_cache.unified_radix_cache import (
            UnifiedRadixCache as cache_cls,
        )
    if getattr(cache_cls, "_cache_wait_diag", False):
        return
    from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeCore

    _install_reclaim_diag(UnifiedTreeCore)
    UnifiedTreeCore.drive_host_eviction = _observe_host_eviction(
        UnifiedTreeCore.drive_host_eviction
    )
    cache_cls._cache_wait_diag = True
    cache_cls.evict = _timed("evict", cache_cls.evict)
    # FULL tokens from a committed load. Auxiliary-only success counts as zero.
    cache_cls.init_load_back = _timed(
        "init_load_back",
        cache_cls.init_load_back,
        tokens_of=_loaded_tokens,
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

    def _execute_and_commit_kv_backup(self, action, write_back=False, **kwargs):
        if write_back and _enabled():
            try:
                _count_sync_backup_reasons(self, action)
            except Exception:  # log-only
                pass
        return (sync_backup if write_back else async_backup)(
            self, action, write_back, **kwargs
        )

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
