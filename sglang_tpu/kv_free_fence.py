"""Hold freed KV pages back from DMAs until in-flight forwards finish.

Under overlap scheduling, the scheduler processes result N-1 while forward N
still runs. A request that finished at N-1 is still in forward N's batch, so
its last pages are freed while forward N is still writing them. DMAs such as
HiCache engine H2D loads and KV arriving on a PD decode server are not ordered
against device compute, so a DMA into one of those pages can land before
forward N's write and be overwritten.

``KVFreeFence`` holds every page freed while a queued forward result is
unprocessed, tagged with the latest formed forward, and releases it once that
result is processed. Which pages a forward writes is never modeled: eviction
frees are held too, since a finished request's tree insert can cover the slot
the in-flight forward writes, unless every evicted node was last inserted or
unlocked before the oldest running forward's batch formed. Allocations inside
``forward_write_target()`` may take held pages, because device compute runs in
launch order and the later forward's write lands last. Every other allocation
uses free pages first and, when short, waits for the in-flight forwards before
taking held ones, so a missed scope costs a device sync, not corrupted KV.

DMA reads have the mirror hazard: a device-to-host backup issued while a forward
is in flight can copy a slot that forward has not written yet, such as the last
slot of a request that finished at N-1 and was inserted into the tree.
``after_in_flight`` runs a DMA read once the forwards formed so far are done.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from contextlib import contextmanager
from typing import TYPE_CHECKING, Callable, Deque, Iterator, List, Optional, Tuple

import msgspec
import torch

if TYPE_CHECKING:
    from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
    from sglang.srt.speculative.spec_registry import CustomSpecAlgo
    from sglang_tpu.allocator_tpu import (
        TpuPagedTokenToKVPoolAllocator,
    )

logger = logging.getLogger(__name__)

# Arbitrary; one stats line a minute while forwards run.
_STATS_LOG_INTERVAL_S = 60.0


class _AfterInFlight(msgspec.Struct, frozen=True):
    """A callback awaiting every forward formed up to ``seq``."""

    seq: int
    callback: Callable[[], None]


class KVFreeFenceStats(msgspec.Struct):
    """Counts since the last stats line, summed over page pools. Device syncs
    per non-forward pool allocation rise if eviction frees stop skipping the hold."""

    pages_held: int = 0
    pages_freed_idle: int = 0
    pages_freed_past_write_horizon: int = 0
    pages_borrowed: int = 0
    backups_past_write_horizon: int = 0
    non_forward_allocs: int = 0
    device_syncs: int = 0
    device_sync_s: float = 0.0


class KVFreeFence:
    """Tracks formed, unprocessed forwards for the TPU paged allocators."""

    def __init__(self, synchronize_device: Callable[[], None]) -> None:
        # Imported here: the unified cache components import the SWA allocator,
        # which imports this module on TPU.
        from sglang.srt.mem_cache.unified_cache.components.base import (
            get_and_increase_time_counter,
        )

        self._time_counter = get_and_increase_time_counter
        self._synchronize_device = synchronize_device
        self._formed = 0
        # (seq, formation time on the radix tree's counter, result) of formed
        # forwards whose results are unprocessed; result is None until launch.
        self._in_flight: Deque[Tuple[int, float, object]] = deque()
        # Latest seq a device sync has covered.
        self._device_done = 0
        self._forward_write_target = False
        self._free_write_horizon: Optional[float] = None
        self._after: Deque[_AfterInFlight] = deque()
        self._allocators: List[TpuPagedTokenToKVPoolAllocator] = []
        # SGLANG_TPU_HICACHE_BACKUP_AUDIT: (forward seq, token slots it writes) of the
        # first attached (full-attention) pool, and the counts of the stats window.
        self.audit = False
        self._audit_writes: Deque[Tuple[int, torch.Tensor]] = deque()
        self._audit_counts = [0, 0, 0, 0, 0]
        self.stats = KVFreeFenceStats()
        self._stats_since = time.monotonic()

    def attach(self, allocator: TpuPagedTokenToKVPoolAllocator) -> None:
        allocator.kv_free_fence = self
        self._allocators.append(allocator)

    @property
    def in_forward_write_target(self) -> bool:
        return self._forward_write_target

    def hold_tag(self, *, num_pages: int) -> Optional[int]:
        """Forward ``num_pages`` pages freed now must wait for, or None to free
        them at once."""
        oldest_running = next(
            (t for seq, t, _ in self._in_flight if seq > self._device_done), None
        )
        if oldest_running is None:
            self.stats.pages_freed_idle += num_pages
            return None
        if (
            self._free_write_horizon is not None
            and self._free_write_horizon < oldest_running
        ):
            self.stats.pages_freed_past_write_horizon += num_pages
            return None
        self.stats.pages_held += num_pages
        return self._formed

    def audit_note_forward_writes(self, allocator, token_indices: torch.Tensor) -> None:
        """Audit: ``token_indices`` (host) were just allocated as a forward's write
        target; the forward is the batch being formed, or formed and not launched."""
        if not self.audit or not self._allocators or allocator is not self._allocators[0]:
            return
        forming = self._formed + 1
        if self._in_flight and self._in_flight[-1][2] is None:
            forming = self._formed
        self._audit_writes.append(
            (forming, token_indices.detach().to("cpu", torch.int64).reshape(-1).clone())
        )

    def audit_backup(
        self, device_indices: torch.Tensor, write_horizon: Optional[float]
    ) -> None:
        """Audit: does a backup of ``device_indices`` (full-attention pool slots) copy
        a slot a forward not yet finished writes? Counted apart for backups the write
        horizon test passes (must be none) and the ones it defers (the control)."""
        if not self.audit:
            return
        passes = self.no_running_forward_writes(write_horizon)
        live = [slots for seq, slots in self._audit_writes if seq > self._device_done]
        indices = device_indices.detach().to("cpu", torch.int64).reshape(-1)
        overlap = bool(live) and bool(torch.isin(indices, torch.cat(live)).any())
        counts = self._audit_counts
        counts[0 if passes else 2] += 1
        counts[1 if passes else 3] += int(overlap)
        counts[4] = max(counts[4], sum(slots.numel() for slots in live))
        if passes and overlap:
            logger.error(
                "KV free fence audit: a backup past the write horizon copies a slot "
                "a running forward writes (%d slots, horizon %s)",
                indices.numel(),
                write_horizon,
            )

    def no_running_forward_writes(self, write_horizon: Optional[float]) -> bool:
        """Whether values last inserted or unlocked at ``write_horizon`` (the radix
        tree's counter) are out of every running forward's reach: the test
        ``hold_tag`` applies to frees, for DMA reads."""
        if write_horizon is None:
            return False
        oldest_running = next(
            (t for seq, t, _ in self._in_flight if seq > self._device_done), None
        )
        return oldest_running is None or write_horizon < oldest_running

    def on_batch_formed(self) -> None:
        """Call once the next batch's requests are fixed, before any result is
        processed ahead of its launch: that processing can finish a request
        the batch still writes."""
        assert not self._in_flight or self._in_flight[-1][2] is not None
        self._formed += 1
        self._in_flight.append((self._formed, self._time_counter(), None))

    def on_forward_launched(self, result) -> None:
        """Call when the formed batch's result is queued for deferred
        processing (overlap)."""
        seq, formed_at, pending = self._in_flight.pop()
        assert pending is None
        self._in_flight.append((seq, formed_at, result))

    def on_forward_done(self, result) -> None:
        """Call after ``result`` is processed; its ``copy_done`` must cover every
        KV write of its forward. Results processed without being queued are a
        no-op."""
        if not self._in_flight or self._in_flight[0][2] is not result:
            # Queued results are processed in order; a skipped one would hold
            # its pages forever.
            assert all(queued is not result for _, _, queued in self._in_flight)
            return
        self._in_flight.popleft()
        if result.copy_done is not None:
            result.copy_done.synchronize()
        # Pages tagged with a forward still in flight stay held.
        oldest = self._in_flight[0][0] if self._in_flight else self._formed + 1
        self._release(oldest - 1)
        self._maybe_log_stats()

    def wait_for_in_flight(self) -> None:
        """Block until every in-flight forward finishes, then release the
        pages freed during them."""
        # A device sync covers every queued KV write, including ones issued
        # after a result's copy_done.
        launched = self._formed
        if self._in_flight and self._in_flight[-1][2] is None:
            launched -= 1
        start = time.perf_counter()
        self._synchronize_device()
        self.stats.device_syncs += 1
        self.stats.device_sync_s += time.perf_counter() - start
        self._device_done = launched
        self._release(launched)

    def after_in_flight(self, callback: Callable[[], None]) -> None:
        """Run ``callback`` once every forward formed so far has finished: now
        if none is running, else when that forward's result is processed or a
        device sync covers it. Callbacks run in registration order."""
        if not self._after and all(
            seq <= self._device_done for seq, _, _ in self._in_flight
        ):
            callback()
            return
        self._after.append(_AfterInFlight(self._formed, callback))

    def _release(self, completed: int) -> None:
        for allocator in self._allocators:
            allocator.release_held_pages(completed)
        while self._after and self._after[0].seq <= completed:
            self._after.popleft().callback()
        while self._audit_writes and self._audit_writes[0][0] <= completed:
            self._audit_writes.popleft()

    def _maybe_log_stats(self) -> None:
        now = time.monotonic()
        if now - self._stats_since < _STATS_LOG_INTERVAL_S:
            return
        stats, self.stats = self.stats, KVFreeFenceStats()
        window_s, self._stats_since = now - self._stats_since, now
        held_queues = {
            id(allocator.held_pages): allocator.held_pages
            for allocator in self._allocators
        }.values()
        logger.info(
            "KV free fence over %.0fs: pages held %d, freed idle %d, freed past "
            "write horizon %d, borrowed %d, held now %d; non-forward pool "
            "allocations %d, device syncs %d (%.3f per allocation, %.1f ms); "
            "backups issued past write horizon %d",
            window_s,
            stats.pages_held,
            stats.pages_freed_idle,
            stats.pages_freed_past_write_horizon,
            stats.pages_borrowed,
            sum(held.num_pages for held in held_queues),
            stats.non_forward_allocs,
            stats.device_syncs,
            stats.device_syncs / max(stats.non_forward_allocs, 1),
            stats.device_sync_s * 1e3,
            stats.backups_past_write_horizon,
        )
        if self.audit:
            counts, self._audit_counts = self._audit_counts, [0, 0, 0, 0, 0]
            logger.info(
                "KV free fence audit over %.0fs: backups past the write horizon %d "
                "(copying a slot a running forward writes: %d), deferred backups %d "
                "(copying such a slot: %d); largest running write set %d slots",
                window_s,
                *counts,
            )

    @contextmanager
    def freeing_values_written_before(
        self, write_horizon: Optional[float]
    ) -> Iterator[None]:
        """Frees here are of values no forward formed after ``write_horizon``
        writes; they skip the hold if every running forward formed later."""
        prev, self._free_write_horizon = self._free_write_horizon, write_horizon
        try:
            yield
        finally:
            self._free_write_horizon = prev

    @contextmanager
    def forward_write_target(self) -> Iterator[None]:
        """Allocations here are written only by forwards, which run after the
        in-flight ones, so they may take pages those forwards still write."""
        prev, self._forward_write_target = self._forward_write_target, True
        try:
            yield
        finally:
            self._forward_write_target = prev


class _DeferredDmaEvent:
    """Completion of a DMA read whose issue waits on ``after_in_flight``.

    ``query`` reports not ready until the DMA is issued and done.
    ``synchronize`` (a blocking caller) waits for the in-flight forwards first.
    """

    _warned = False

    def __init__(self, fence: KVFreeFence, issue: Callable[[], object]) -> None:
        self._fence = fence
        self._issue_dma = issue
        self._event = None

    def issue(self) -> None:
        if self._event is None:
            self._event = self._issue_dma()

    def query(self) -> bool:
        return self._event is not None and self._event.query()

    def synchronize(self) -> None:
        if self._event is None:
            self._fence.wait_for_in_flight()
        if self._event is None:
            # Registered against a batch formed but not launched, which a
            # device sync cannot cover. Only a blocking write-back eviction
            # reaches this, and it takes the least recently used nodes, not
            # the tail just inserted; issue unfenced rather than stall.
            if not _DeferredDmaEvent._warned:
                _DeferredDmaEvent._warned = True
                logger.warning(
                    "Blocking on a KV backup before the formed batch launches; "
                    "issuing it unfenced."
                )
            self.issue()
        self._event.synchronize()

    def record(self, *args, **kwargs) -> None:
        return None

    def wait(self, *args, **kwargs) -> None:
        return None


def fence_hicache_backups(controller, fence: KVFreeFence, tree_cache=None) -> None:
    """Defer the tree's HiCache engine backups behind in-flight forwards. Only
    the tree's controller backs up pages a running forward can still write;
    other controllers (e.g. the decode offload manager's) read finished KV and
    stay unfenced. ``controller`` is None when the tree has no HiCache
    controller (external linker)."""
    from sglang_tpu.tpu_dma_hybrid_cache_controller import TpuDMAHybridCacheController

    if controller is None:
        return
    assert isinstance(controller, TpuDMAHybridCacheController), type(
        controller
    ).__name__
    controller.kv_free_fence = fence
    from sglang_tpu.envs import envs

    core = getattr(tree_cache, "tree_core", None)
    unfenced = envs.SGLANG_TPU_HICACHE_BACKUP_PAST_WRITE_HORIZON.get()
    fence.audit = envs.SGLANG_TPU_HICACHE_BACKUP_AUDIT.get()
    if core is None or not (unfenced or fence.audit):
        return

    def node_write_horizon(node_ids) -> Optional[float]:
        """Latest write horizon of the nodes a backup copies; None when unknown."""
        try:
            return max(core.node_by_id(node_id).write_horizon for node_id in node_ids)
        except (KeyError, ValueError, AttributeError):
            return None

    controller.node_write_horizon = node_write_horizon
    controller.unfenced_backups = unfenced
    logger.info(
        "HiCache backups past the write horizon: issued unfenced %s, audit %s.",
        unfenced,
        fence.audit,
    )


def deferred_dma_read(
    fence: Optional[KVFreeFence],
    issue: Callable[[], object],
    write_horizon: Optional[float] = None,
):
    """Issue a DMA that reads KV pages once no in-flight forward may still write
    them; returns its completion event. Without a fence, issues at once. So does a
    read of values no running forward writes (``write_horizon`` given and before
    the oldest running forward's batch formed): DMAs are not ordered against
    device compute, so the copy then runs under the forward."""
    if fence is None:
        return issue()
    if fence.no_running_forward_writes(write_horizon):
        fence.stats.backups_past_write_horizon += 1
        return issue()
    event = _DeferredDmaEvent(fence, issue)
    fence.after_in_flight(event.issue)
    return event


class HeldPages:
    """FIFO of (forward tag, page ids) freed while that forward was in flight."""

    def __init__(self) -> None:
        self._entries: Deque[Tuple[int, torch.Tensor]] = deque()
        self.num_pages = 0

    def push(self, tag: int, page_ids: torch.Tensor) -> None:
        if page_ids.numel() == 0:
            return
        self._entries.append((tag, page_ids))
        self.num_pages += page_ids.numel()

    def pop_released(self, completed: int) -> List[torch.Tensor]:
        """Pages whose forward has completed; tags are non-decreasing."""
        released = []
        while self._entries and self._entries[0][0] <= completed:
            released.append(self._entries.popleft()[1])
        self.num_pages -= sum(ids.numel() for ids in released)
        return released

    def borrow(self, num_pages: int) -> torch.Tensor:
        """Take ``num_pages`` held pages for a forward allocation."""
        assert 0 < num_pages <= self.num_pages
        taken = []
        remaining = num_pages
        while remaining > 0:
            tag, ids = self._entries.popleft()
            if ids.numel() > remaining:
                self._entries.appendleft((tag, ids[remaining:]))
                ids = ids[:remaining]
            taken.append(ids)
            remaining -= ids.numel()
        self.num_pages -= num_pages
        return torch.cat(taken)


def assert_not_forward_write_target(allocator: BaseTokenToKVPoolAllocator) -> None:
    """A DMA lands whenever it lands, so its target must never be a page an
    in-flight forward may still write: only forward allocations may borrow."""
    fence = allocator.kv_free_fence
    assert fence is None or not fence.in_forward_write_target, (
        "A DMA target was allocated inside forward_write_target()"
    )


def _page_pools(
    allocator: BaseTokenToKVPoolAllocator,
) -> List[BaseTokenToKVPoolAllocator]:
    from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator

    if isinstance(allocator, SWATokenToKVPoolAllocator):
        return [allocator.full_attn_allocator, allocator.swa_attn_allocator]
    return [allocator]


def kv_free_fence_unsupported_reason(
    allocator: BaseTokenToKVPoolAllocator,
    *,
    spec_algorithm: SpeculativeAlgorithm | CustomSpecAlgo,
    copies_draft_tail: bool,
) -> Optional[str]:
    """Why a fence on ``allocator`` would miss KV writes, or None: it hooks only
    TPU paged pools, and needs every KV write to precede a copied result tensor."""
    from sglang_tpu.allocator_tpu import (
        TpuPagedTokenToKVPoolAllocator,
    )

    if not spec_algorithm.supports_kv_free_fence(copies_draft_tail=copies_draft_tail):
        # copy_done would complete before the KV writes that follow every copy.
        hint = (
            " unless SGLANG_TPU_ASYNC_COPY_WORKER is on"
            if spec_algorithm.supports_kv_free_fence(copies_draft_tail=True)
            else ""
        )
        return (
            f"{spec_algorithm.name} speculative decoding is not supported with "
            f"the KV free fence under overlap scheduling on TPU{hint}."
        )
    pools = _page_pools(allocator)
    if not all(isinstance(pool, TpuPagedTokenToKVPoolAllocator) for pool in pools):
        return (
            "The KV free fence needs TPU paged KV allocators; got "
            f"{[type(pool).__name__ for pool in pools]} under "
            f"{type(allocator).__name__}."
        )
    return None


def install_kv_free_fence(
    allocator: BaseTokenToKVPoolAllocator,
    *,
    synchronize_device: Callable[[], None],
    spec_algorithm: SpeculativeAlgorithm | CustomSpecAlgo,
    copies_draft_tail: bool,
) -> KVFreeFence:
    """Attach a fence to ``allocator`` and its page pools. Raises if
    ``kv_free_fence_unsupported_reason`` gives a reason."""
    reason = kv_free_fence_unsupported_reason(
        allocator,
        spec_algorithm=spec_algorithm,
        copies_draft_tail=copies_draft_tail,
    )
    if reason is not None:
        raise ValueError(reason)
    fence = KVFreeFence(synchronize_device)
    allocator.kv_free_fence = fence
    for pool in _page_pools(allocator):
        fence.attach(pool)
    return fence
