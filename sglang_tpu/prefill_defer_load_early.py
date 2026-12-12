# SPDX-License-Identifier: Apache-2.0
"""Issue a passed-over request's host load-back while other forwards run.

Why: a queued request whose host load-back must first make room is passed over
     (``prefill_defer_host_loads``) until the room is free, and
     is then admitted by the unmodified path, which issues the host-to-device
     copy at admission. The forward of that batch waits for the copy (measured:
     the wait rose from 75 ms to 189 ms a batch, because the copy starts late
     and behind the backups issued for the room).
How: on wherever host loads are deferred (a write_back P/D prefill engine) and
     ``early_load_unsupported_reason`` finds nothing; no switch. At the pass that finds the room of a passed-over request
     free, ``EarlyHostLoads.issue`` takes the load's device pages and issues the
     copy at once; the request stays passed over. The pages are in no tree node
     and in no request's rows: the tree still says the prefix is on host only.
     ``poll``, at the start of every formation pass, asks whether the copy is
     done on every rank (``UnifiedRadixCache._all_reduce``, MIN, as
     ``loading_check`` does) and only then commits the pages into the tree with
     the cache's own ``_commit_load_back``. The next match of the request finds
     its prefix on device, it is admitted with nothing to load, and its forward
     waits for no copy.

Why the pages stay out of the tree until the ack (and are not committed at the
issue under a mark): a committed node is read through its page indices by
everything that walks the tree or a request's rows, and none of those paths
looks at a load in flight. ``load_back_pending_id`` only keeps the host copy
from being reclaimed as a duplicate, and the load's receipt lock only keeps the
node from being evicted; a match of another request returns the node as device
prefix, a forward launched on it reads the pages, the P/D sender lists them, a
result's insert and a chunk's checkpoint repoint rows to them, the copy-ahead
window may issue their backup. The unmodified path is safe only because the
batch that issued the load is the next one launched and its forward waits for
the copy on the scheduler thread, so everything later is ordered after it. An
early load has no such batch. Kept out of the tree, the pages have no reader to
keep away: they are allocated (the allocator hands them to nobody else), not
named by any node (no match, eviction, backup, demote, send, checkpoint or
offload reaches them) and not in any request's rows (no forward reads or writes
them).

Rules (the reasons are next to each check):
  * Copy targets are pages that are free now: not held by the KV free fence (a
    forward in flight may still write those) and not staged behind a reuse
    guard event (merging those waits for it). ``_targets_free`` checks it from
    counts before anything is taken, so the allocation waits for nothing and
    borrows nothing; nothing is evicted for an early load. If an early load is
    ever seen to sync the device, early loads turn themselves off.
  * The host pages the copy reads are host-locked by the load itself, every
    node of the path and every component, from the issue until the ack, whatever
    happens to the request's pin.
  * The pages go back to the allocator only after the copy is done on every
    rank: a request that is aborted, leaves the queue or is admitted by another
    path while its copy is in flight leaves the load to be released at its ack.
  * At the ack the load is committed only if the tree still asks for exactly
    the host pages that were copied (``build_load_back_spec`` again, compared
    index for index). Another request that matched the same prefix meanwhile
    saw it on host and loaded it by the unmodified path into pages of its own;
    the spec then differs and the early pages are released.
  * A committed prefix is device-locked until its request is admitted or leaves
    the queue, so nothing evicts it in between.
  * No wait is added where there was none. ``settle`` blocks for a copy only
    where the unmodified path would itself wait for that same copy: at the
    start of a pass in which the request may no longer be passed over (its
    bound in batches is reached, or the pass passes nobody over), in the retry
    of a pass that admitted nothing, and before a cache reset.
  * Every decision reads state every rank shares: the tree, the allocators'
    free page counts, the loads issued (each rank issues the same ones in the
    same passes) and the reduced ack. No clock.
AROUND nothing: ``HostLoadDeferral`` calls this directly.
Upstream PR or issue: sgl-project/sglang-torchtpu#2843.
Remove when: core issues host loads for queued requests itself.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Iterable, Optional

import torch

from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.kv.plan import TREE_STATE
from sglang.srt.mem_cache.unified_cache.components import CacheTransferPhase

if TYPE_CHECKING:
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
    from sglang_tpu.hicache_write_back_copy_ahead import WriteBackCopyAhead

logger = logging.getLogger(__name__)

# The copy is in flight; its pages are in no tree node.
PENDING = "pending"
# Acknowledged on every rank and committed: the request's device prefix, locked.
LANDED = "landed"
# Nothing of it is held any more.
DONE = "done"


class EarlyLoad:
    """One host-to-device copy issued for a passed-over request."""

    __slots__ = (
        "anchor",
        "tokens",
        "op",
        "event",
        "kv_xfer",
        "comp_xfers",
        "host_locks",
        "device_lock",
        "state",
        "abandoned",
    )

    def __init__(self, *, anchor, tokens, op, event, kv_xfer, comp_xfers, host_locks):
        # The matched node the load anchors on, and its Full-KV tokens.
        self.anchor = anchor
        self.tokens = tokens
        # The controller's operation (it names the device pages) and the copy's
        # event on this rank.
        self.op = op
        self.event = event
        # The transfers as built at the issue: what was copied from where.
        self.kv_xfer = kv_xfer
        self.comp_xfers = comp_xfers
        self.host_locks = host_locks
        self.device_lock = None
        self.state = PENDING
        # Its request is gone or was admitted by another path: release at the ack.
        self.abandoned = False


def early_load_unsupported_reason(cache: UnifiedRadixCache) -> Optional[str]:
    """Why ``cache`` cannot issue early loads, or None."""
    controller = cache.cache_controller
    if not hasattr(controller, "load_detached"):
        return "it needs the TPU DMA hybrid cache controller"
    if getattr(controller, "kv_storage", None) is not None:
        return "it does not take owner rows from a KV storage"
    if cache.slot_id(TREE_STATE) is not None:
        # A freed state slot is not held by the fence; such a load waits.
        return "it does not load request state (mamba) slots"
    allocator = cache.token_to_kv_pool_allocator
    if getattr(allocator, "c128_attn_allocator", None) is not None:
        return "it does not support the c128 sidecar allocator"
    if allocator.hands_out_virtual_ids:
        return "it does not support allocators that hand out virtual ids"
    return None


def _same_source(issued: Any, now: Any) -> bool:
    """Whether transfer ``now`` copies exactly the host pages ``issued`` did."""
    return (
        issued.name == now.name
        and issued.host_indices is not None
        and now.host_indices is not None
        and issued.host_indices.shape == now.host_indices.shape
        and bool(torch.equal(issued.host_indices, now.host_indices))
    )


class EarlyHostLoads:
    """Issues, polls and commits the early loads of passed-over requests."""

    def __init__(
        self, *, cache: UnifiedRadixCache, copy_ahead: WriteBackCopyAhead, stats: Any
    ) -> None:
        self._cache = cache
        self._copy_ahead = copy_ahead
        # The deferral's counters (``early_*``), reset by its log line.
        self._stats = stats
        # Copies in flight, in issue order; the same list on every rank.
        self._inflight: list[EarlyLoad] = []
        # Committed loads whose device lock is still held.
        self._landed: list[EarlyLoad] = []
        # Set when an early load waited for the device although its targets
        # were counted free: the count is wrong for this pool, so stop.
        self.off = False

    # ----- reads ----------------------------------------------------------------

    @property
    def num_inflight(self) -> int:
        return len(self._inflight)

    @property
    def num_landed(self) -> int:
        return len(self._landed)

    def _device_syncs(self) -> int:
        fence = getattr(self._cache.token_to_kv_pool_allocator, "kv_free_fence", None)
        return getattr(getattr(fence, "stats", None), "device_syncs", 0)

    def _targets_free(self, full_tokens: int, window_tokens: int) -> bool:
        """Whether the load's copy targets can be taken now from pages that are
        free, not held by the fence and not staged behind a guard event: the
        allocation then neither waits, nor evicts, nor takes a page a running
        forward may still write."""
        from sglang_tpu.allocator_tpu import TpuPagedTokenToKVPoolAllocator
        from sglang_tpu.unified_kv_pool import _waitless_free_pages

        allocator = self._cache.token_to_kv_pool_allocator
        probe = getattr(allocator, "load_targets_free", None)
        if probe is not None:
            # The TPU unified pool: Full and window pages of one page store, and
            # the draft sidecar pages the window pages bind.
            return probe(full_tokens, window_tokens)
        page_size = self._cache.page_size
        full_pool = getattr(allocator, "full_attn_allocator", allocator)
        window_pool = getattr(allocator, "swa_attn_allocator", None)
        for pool, tokens in ((full_pool, full_tokens), (window_pool, window_tokens)):
            if tokens <= 0:
                continue
            if isinstance(pool, TpuPagedTokenToKVPoolAllocator):
                if (
                    # A sidecar binds pages of a second pool on each take.
                    getattr(pool, "_sidecar", None) is not None
                    or -(-tokens // page_size) > _waitless_free_pages(pool)
                ):
                    return False
            elif pool is full_pool:
                # An allocator without the fence's held pages or staging.
                if self._copy_ahead.free_device_tokens() < tokens:
                    return False
            else:
                # A window pool this does not size: left to admission.
                return False
        return True

    # ----- issue ----------------------------------------------------------------

    def issue(self, anchor: int) -> Optional[EarlyLoad]:
        """Issue the host-to-device copy of the path of matched node ``anchor``
        now, into pages kept out of the tree; None when it is not issued (the
        request then takes the unmodified path). Called with the anchor's host
        match locked, as ``prepare_load_back`` is."""
        if self.off:
            return None
        from sglang_tpu.disaggregation.decode_dram_offload.radix_host_ops import (
            lock_host_path,
            unlock_host_path,
        )

        cache = self._cache
        core = cache.tree_core
        stats = self._stats
        kv_xfer, comp_xfers = core.build_load_back_spec(anchor)
        tokens = len(kv_xfer.host_indices)
        # What the unmodified load would skip, or a foreign load-back's pin
        # (an empty spec): left to the unmodified path.
        if tokens < max(1, cache.load_back_threshold):
            stats.early_declined += 1
            return None
        window_tokens = 0
        for transfers in comp_xfers.values():
            for transfer in transfers:
                if transfer.name != PoolName.SWA or transfer.host_indices is None:
                    stats.early_declined += 1
                    return None
                window_tokens += len(transfer.host_indices)
        if not self._targets_free(tokens, window_tokens):
            stats.early_no_room += 1
            return None

        # The copy reads these host pages until its ack, whatever becomes of
        # the request's own pin (dropped when the host tier is stuck).
        host_locks = lock_host_path(cache, core.node_by_id(anchor))
        aux = [transfer for transfers in comp_xfers.values() for transfer in transfers]
        aux.extend(
            cache._build_sidecar_transfers(
                CacheTransferPhase.LOAD_BACK, kv_xfer, comp_xfers
            )
        )
        syncs = self._device_syncs()
        issued = cache.cache_controller.load_detached(
            host_indices=kv_xfer.host_indices,
            node_id=anchor,
            extra_pools=aux or None,
        )
        if self._device_syncs() != syncs:
            # Deterministic: the same allocator state on every rank.
            self.off = True
            logger.warning(
                "Prefill early host load: a load waited for the device although "
                "its pages were counted free; early loads are off from here."
            )
        if issued is None:
            unlock_host_path(cache, host_locks)
            stats.early_no_room += 1
            return None
        op, event = issued
        load = EarlyLoad(
            anchor=anchor,
            tokens=tokens,
            op=op,
            event=event,
            kv_xfer=kv_xfer,
            comp_xfers=comp_xfers,
            host_locks=host_locks,
        )
        self._inflight.append(load)
        stats.early_issued += 1
        stats.early_issued_tokens += tokens
        return load

    # ----- ack ------------------------------------------------------------------

    def poll(self) -> None:
        """Start of a formation pass: finish the copies that are done on every
        rank. One reduce while a copy is in flight, none otherwise; nothing
        blocks. Every rank holds the same copies in the same order."""
        if not self._inflight:
            return
        done = torch.tensor(
            [int(load.event.query()) for load in self._inflight],
            dtype=torch.int,
            device="cpu",
        )
        self._cache._all_reduce(done, torch.distributed.ReduceOp.MIN)
        for load, landed in zip(list(self._inflight), done.tolist()):
            if landed:
                self._finish(load)

    def settle(self, loads: Iterable[Optional[EarlyLoad]]) -> None:
        """Wait on this rank for the copies of ``loads`` still in flight and
        finish them. Every rank waits for its own copy at the same point, so no
        reduce is needed. Only where the unmodified path would wait for the same
        copy: see the module docstring."""
        for load in loads:
            if load is not None and load.state == PENDING:
                self._stats.early_waits += 1
                self._finish(load)

    def _finish(self, load: EarlyLoad) -> None:
        """The copy of ``load`` is done on every rank (or is waited for here):
        commit its pages as the device prefix, or give them back."""
        from sglang_tpu.disaggregation.decode_dram_offload.radix_host_ops import (
            unlock_host_path,
        )

        # A no-op where the copy has landed; a PP stage behind the first waits
        # here for its own copy, as in loading_check.
        load.event.synchronize()
        self._inflight.remove(load)
        cache = self._cache
        stats = self._stats
        if not load.abandoned and self._commit(load):
            load.state = LANDED
            # Nothing evicts the prefix before its request is admitted.
            load.device_lock = cache.inc_lock_ref(load.anchor).to_dec_params()
            self._landed.append(load)
            stats.early_acked += 1
            stats.early_acked_tokens += load.tokens
        else:
            cache.cache_controller.free_detached_load(load.op)
            load.state = DONE
            stats.early_released += 1
        unlock_host_path(cache, load.host_locks)
        load.host_locks = None

    def _commit(self, load: EarlyLoad) -> bool:
        """Make the copied pages the device values of the path, if the tree
        still asks for exactly what was copied; False: nothing was changed."""
        cache = self._cache
        core = cache.tree_core
        try:
            kv_xfer, comp_xfers = core.build_load_back_spec(load.anchor)
        except KeyError:
            # The anchor left the tree.
            return False
        if not _same_source(load.kv_xfer, kv_xfer) or set(comp_xfers) != set(
            load.comp_xfers
        ):
            # Another load took the path, or part of it, meanwhile.
            return False
        for slot, transfers in comp_xfers.items():
            issued = load.comp_xfers[slot]
            if len(issued) != len(transfers) or not all(
                _same_source(old, new) for old, new in zip(issued, transfers)
            ):
                return False
        for slot, transfers in comp_xfers.items():
            for old, new in zip(load.comp_xfers[slot], transfers):
                new.device_indices = old.device_indices
        cache._commit_load_back(
            load.anchor, load.op.device_indices, kv_xfer, comp_xfers
        )
        # The copy has landed: no pin to hold until a later ack.
        core.finish_load_back(load.anchor)
        return True

    # ----- the request ----------------------------------------------------------

    def admitted(self, load: EarlyLoad) -> None:
        """Its request is in the batch just formed."""
        stats = self._stats
        if load.state == PENDING:
            # By a path that could not pass it over: that path loaded the prefix
            # into pages of its own, and these go back at the ack.
            load.abandoned = True
            stats.early_admitted_pending += 1
        elif load.state == LANDED:
            # The request holds its own lock on the prefix by now.
            self._unlock(load)
            stats.early_admitted += 1

    def departed(self, load: EarlyLoad) -> None:
        """Its request left the waiting queue without being admitted."""
        if load.state == PENDING:
            load.abandoned = True
        elif load.state == LANDED:
            # The prefix stays in the cache as any other device node.
            self._unlock(load)
            self._stats.early_left_cached += 1

    def _unlock(self, load: EarlyLoad) -> None:
        self._cache.dec_lock_ref(load.anchor, load.device_lock)
        load.device_lock = None
        load.state = DONE
        self._landed.remove(load)

    def release_all(self) -> None:
        """Before a cache reset, while the nodes still exist: wait for every
        copy in flight (a page still being copied must not go back to a free
        list, as in the controller's own reset), give the pages back, and let
        go of every lock."""
        for load in list(self._inflight):
            load.abandoned = True
            self._stats.early_waits += 1
            self._finish(load)
        for load in list(self._landed):
            self._unlock(load)
