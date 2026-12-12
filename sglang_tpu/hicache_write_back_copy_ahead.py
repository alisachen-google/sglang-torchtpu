# SPDX-License-Identifier: Apache-2.0
"""Copy the next eviction victims to host ahead of write_back evictions.

Why: under ``--hicache-write-policy write_back`` the unified cache copies a
     victim's KV to host at eviction time and waits for the copy before it
     frees the device pages. On TPU the engine D2H is a background DMA that
     is also fenced behind every in-flight forward, so each such eviction
     stalls the scheduler for a device sync plus the copy, on the allocation
     path of the batch being formed.
How: ``WriteBackCopyAhead`` keeps the next ``copy_ahead_tokens`` of KV in
     eviction order, the copy-ahead window, copied to host. Eviction still
     runs only when allocation needs pages, and the copied nodes stay on
     device until then. Once per scheduler step, after the cache's own ack
     poll, it walks the two orders the eviction takes (FULL device leaves by
     eviction priority, a parent once its last device child is covered; and,
     with its own share of the window, the SWA LRU) and issues a
     write-through style backup, locked until its ack, for every victim in
     the window without a host copy. The per-step poll reaps the acks and
     releases the locks, so an eviction demotes those victims without
     waiting; a victim past the window takes the synchronous path, which
     does not wait for window copies. An eviction that comes up short behind
     window copies waits for them once and walks again.
     AFTER UnifiedRadixCache.init_hicache (attach the window), REPLACE
     UnifiedRadixCache._evict (skip the trailing drain; retry once behind
     window copies), AFTER UnifiedRadixCache.check_hicache_events (refill the
     window; under free-ahead, demote acked victims first), ADD
     UnifiedRadixCache.poll_free_ahead_while_waiting (the same on a pass of the
     P/D prefill's result wait), AROUND UnifiedRadixCache._finish_write_through_ack (a window
     copy's lock release leaves the write horizon alone), AROUND
     UnifiedRadixCache.writing_check and REPLACE
     UnifiedRadixCache.backup_node_for_write_back (a synchronous write_back
     wait skips window copies it does not depend on). Only TPU DMA write_back
     caches take the new arms.
Upstream PR or issue: not filed; the walk reads the Python tree core.
Remove when: core backs up the eviction frontier asynchronously itself.

Every Full host copy of a node inside the window is pinned, whoever made it, or
host pressure would reclaim it as a duplicate and the next step would copy the
same victim again. Outside the window it is an ordinary duplicate, so the host
pins at most ``copy_ahead_tokens`` of duplicates. A window of 0 keeps the
synchronous policy.

Free-ahead (``SGLANG_TPU_HICACHE_FREE_AHEAD=<tokens>``, off by default) keeps that
many Full-KV tokens of device pages free, so an allocation rarely finds a shortfall
and the eviction rarely runs on the batch-formation path. ``free_ahead`` demotes
window victims early, at the HiCache poll, under these rules:
  * A victim is demoted only when its host copy is complete: the node is backed up,
    no component state is device-only, and no copy of it is pending. A pending mark
    is cleared only by ``_finish_write_through_ack``, which the poll drives from the
    ack count MIN-reduced over the ranks, so the copy has landed on every rank.
    ``free_ahead`` issues no copy and waits for none.
  * Victims come from the eviction's own Full device walk
    (``_evict_device_next_node``, hence ``_device_eviction_key``), and the walk stops
    at the first victim that is not ready: the demoted nodes are a prefix of what an
    eviction of the same size would take. The walk offers only unlocked device
    leaves, so a node a running or queued request (or a copy in flight) locks is
    never demoted.
  * A victim whose pages the KV free fence would hold (written since the oldest
    running forward's batch formed) also stops the walk: its pages would not count
    toward the reserve until that forward retires.
  * Every input is the same on every rank: tree and allocator state, the fence's
    formed and retired forwards, the reduced ack count. The poll runs at batch
    formation and, on the P/D prefill, on each pass of the result wait, whose passes
    the ranks leave together (the readiness of the result is MIN-reduced).
Only the Full pool has a reserve; a window pool's shortfall is evicted as before.

Room demand (``room_demand_tokens``, set by ``prefill_defer_host_loads`` for one
queued request at a time; 0 otherwise) is a free-ahead target and a window size for
that one request: while it is set the Full window covers at least the tokens still
to be freed for it and ``free_ahead`` demotes up to it, under the rules above. The
victims and their order are those the request's own eviction would have taken; they
are copied and acknowledged before they leave, where that eviction waits.
``extend_room_demand_tokens`` is the same for a queued request whose prefill extend
would evict, except that pages the KV free fence holds count as free (a forward's own
allocation may take them). ``extend_copy_demand_tokens`` is a window size only (more
tokens to have available, on top of that room): the victims of the next allocations
are copied ahead and stay on device until an eviction takes them. Both size the Full
window and, when the SWA order has one, that window as well.

Host-sparing demands (``demand_spares_host``, set by ``prefill_defer_host_loads``
unless SGLANG_TPU_PREFILL_DEFER_ROOM_EVICTS_HOST is on; False otherwise). The copies
a demand adds, those of victims past the standing window of either order, are issued
only into host room that is free: such a copy never evicts from the host tier, so a
demand cannot push out a host prefix a queued request is about to load. A victim it
leaves uncopied is backed up by its own eviction, as before the demand. The standing
window's copies are unchanged. ``demand_host_tokens`` is the Full host room those
copies would take now, read only; ``inflight_copy_tokens`` and
``standing_window_tokens`` say how much the window has in flight (pending marks are
cleared only by the reduced ack, so every rank reads the same) and how much it may
have without a demand.

Batched window backups (``batch_window_backups``; turned on for a P/D prefill
engine by ``prefill_defer_host_loads.attach_host_load_deferral``, off on every
other engine, and never run once the write policy is no longer write_back). The
Full device walk of an eviction already queues its victims' copies and
waits once (``UnifiedRadixCache._evict_device_walk``). The window (SWA) walk does
not: an internal node whose slice is on device only is copied, waited for and
tombstoned before the walk looks at the next one (``_evict_device_next_node`` ->
``backup_node_for_write_back``), and a leaf it collapses is demoted behind a wait of
its own. With it on, ``evict_with_copy_ahead`` runs the other components'
walks first (the order ``_evict_components`` takes), then has
``copy_before_window_eviction`` issue the copies of the victims the window walk is
about to take, as window copies (``_keep_copied``: locked until the ack), waits once
for exactly those acks, and runs the unmodified window walk, which finds every such
victim backed up and frees it without a copy or a wait. Nothing is freed by the new
code; a victim whose copy could not be issued is still backed up by the walk itself.
The walk mirrored is ``_cover_swa``'s; where the eviction's own order differs
(session-ordered lists, a filtered walk) fewer copies are batched, never a page
freed early. Skipped when the request exceeds what the component can evict (a
request of "everything", as the draft sidecar's reclaim makes) and when the walk's
stop is only observable after each free (``satisfied``).

Allocation reserve (``reserve_ahead_batches``, SGLANG_TPU_HICACHE_RESERVE_AHEAD_BATCHES,
set for a P/D prefill engine by ``attach_host_load_deferral``; 0 on every other
engine). Measured on a TP8 prefill under the overlap loop: a victim the batch's own
eviction has to back up is copied behind the forward in flight (the KV free fence
issues a device-to-host read only once the forwards formed so far are done, unless
the victim is out of their reach), so the wait is the rest of that forward and the
next batch is launched only after it. The copy must therefore be issued a forward
earlier than the allocation that needs its pages. Once an eviction has been asked
for tokens of a pool (Full, or the SWA window pool), that pool is kept
``reserve_ahead_batches`` batches of new tokens free (``note_batch``; the largest of
the last ``_DEMAND_HISTORY_BATCHES`` batches), at the HiCache poll:
  * Full: the reserve is one more target of ``free_ahead`` (pages the fence holds
    count, as for a prefill extend's room: a forward's own allocation takes them).
  * Window: ``free_window_ahead`` takes the victims of the window (SWA) walk in its
    order, one at a time, through the walk itself. A victim the walk would free
    without a copy (its window slice is on host, or stale, or the leaf it collapses
    is backed up) is freed. A victim the walk would back up first gets its copy
    issued here instead, unwaited, as a window copy (``_keep_copied``: locked until
    the ack of every rank); its tokens count as on their way and the walk goes on
    to the next victim, exactly as an eviction run at that moment would pass a
    locked node. A later poll finds the copy acknowledged and frees the victim. A
    victim whose copy cannot be issued stops the walk: its own eviction backs it up.
Nothing is freed before its copy is acknowledged on every rank, nothing locked is
offered by either walk, and every input is rank-consistent (tree, allocator counts,
the batches' sizes, reduced acks). A reserve that runs dry changes nothing: the
allocation evicts as before, after ``land_issued_reserve_copies`` has finished the
reserve's copies whose read is already issued (a wait for the copy only, never for
a forward), so their victims are free to take. Tree cores that order the device walk
by session keep the Full reserve only.
"""

from __future__ import annotations

import heapq
import logging
import math
import time
from collections import deque
from typing import TYPE_CHECKING, Callable, Optional

from sglang.srt.mem_cache.base_prefix_cache import (
    DecLockRefParams,
    EvictParams,
    EvictResult,
    IncLockRefResult,
)
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.kv.plan import TREE_STATE
from sglang.srt.mem_cache.unified_cache.cache_action import BackupKV
from sglang.srt.mem_cache.unified_cache.components import (
    BASE_COMPONENT_TYPE,
    ComponentType,
)
from sglang_tpu.envs import envs as tpu_envs

if TYPE_CHECKING:
    from sglang.srt.mem_cache.unified_cache.unified_tree_core import (
        UnifiedTreeCore,
        UnifiedTreeNode,
    )
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

logger = logging.getLogger(__name__)

# Default window, in prefill chunks. A copy started in a step lands only after
# the forward in flight; measured on gpt-oss-120b TP8, two chunks still left
# 5-10 ms of stall per eviction and four left none.
_COPY_AHEAD_CHUNKS = 4
# Stands in for the chunk when chunked prefill is off.
_DEFAULT_CHUNK_TOKENS = 4096
# The SWA eviction order gets 1/_SWA_WINDOW_DIVISOR of the window when no
# dedicated SWA copy-ahead budget is configured.
_SWA_WINDOW_DIVISOR = 4
# Default independent SWA copy-ahead budget on the unified KV pool.
_DEFAULT_UNIFIED_SWA_COPY_AHEAD_TOKENS = 131072
# Batches whose new tokens size the allocation reserve (the largest of them): long
# enough to span the chunks of one long prompt between two short batches, short
# enough to follow a change of the batch size within seconds.
_DEMAND_HISTORY_BATCHES = 16
# How a poll that found the window pool below its allocation reserve ended
# (``WriteBackCopyAhead.free_window_ahead``), for the log line:
#   on_its_way: the copies awaiting their ack cover the rest, nothing to walk
#   covered: the walk freed victims or issued copies for all of the rest
#   no_victim: no unlocked node is left in the window pool's LRU list
#   copy_in_flight: the walk's next victim has a copy in flight it does not pass
#   copy_not_issued: the next victim's copy could not be issued (no host room,
#     a stale window, a lock); its own eviction backs it up
#   nothing_freed: the walk's step freed no window token
RESERVE_POLL_ENDS = (
    "on_its_way",
    "covered",
    "no_victim",
    "copy_in_flight",
    "copy_not_issued",
    "nothing_freed",
)


def resolve_copy_ahead_tokens(
    *, chunked_prefill_size: Optional[int], page_size: int
) -> int:
    tokens = tpu_envs.SGLANG_TPU_HICACHE_WRITE_BACK_COPY_AHEAD_TOKENS.get()
    if tokens is None:
        chunk = chunked_prefill_size
        if chunk is None or chunk <= 0:
            chunk = _DEFAULT_CHUNK_TOKENS
        tokens = _COPY_AHEAD_CHUNKS * chunk
    if tokens <= 0:
        return 0
    return -(-tokens // page_size) * page_size


def resolve_swa_copy_ahead_tokens(
    *, is_unified_pool: bool, page_size: int
) -> Optional[int]:
    tokens = tpu_envs.SGLANG_TPU_HICACHE_WRITE_BACK_SWA_COPY_AHEAD_TOKENS.get()
    if tokens is None:
        if not is_unified_pool:
            return None
        tokens = _DEFAULT_UNIFIED_SWA_COPY_AHEAD_TOKENS
    if tokens <= 0:
        return 0
    return -(-tokens // page_size) * page_size


class WriteBackCopyAhead:
    """Keeps the eviction frontier of a write_back unified cache copied to host."""

    def __init__(
        self,
        *,
        cache: UnifiedRadixCache,
        copy_ahead_tokens: int,
        swa_copy_ahead_tokens: Optional[int] = None,
        free_ahead_tokens: int = 0,
        batch_window_backups: bool = False,
        reserve_ahead_batches: int = 0,
    ) -> None:
        self._cache = cache
        self.copy_ahead_tokens = copy_ahead_tokens
        self.swa_copy_ahead_tokens = swa_copy_ahead_tokens
        # Full-KV tokens kept free on device by demoting acked victims early; 0: off.
        self.free_ahead_tokens = free_ahead_tokens
        # Full-KV tokens a deferred host load-back needs free on device (pages the
        # fence holds do not count); 0: none. Set and cleared on batch-formation
        # passes only, which the ranks make together.
        self.room_demand_tokens = 0
        # Full-KV tokens a passed-over prefill extend needs available on device
        # (pages the fence holds count); 0: none. A free-ahead target and a
        # window size, like the room demand above.
        self.extend_room_demand_tokens = 0
        # More Full-KV tokens the next prefill extends need available, on top of
        # the extend room: a window size only; 0: none. Set on formation passes.
        self.extend_copy_demand_tokens = 0
        # Whether the copies a demand adds past the standing window are issued
        # only into free host room (never evicting from the host tier).
        self.demand_spares_host = False
        # Such copies left to the victim's own eviction: the host had no room.
        self.num_copies_spared = 0
        # Window copies the host tier had no room for even after evicting all
        # it may. Counted where the copy is tried, the same on every rank.
        self.num_host_full = 0
        # Whether a window (SWA) eviction issues its victims' backups together
        # and waits once. Set for a P/D prefill engine when its loop starts.
        self.batch_window_backups = batch_window_backups
        # Evictions that waited once for copies issued together, and those copies.
        self.num_batched_window_waits = 0
        self.num_batched_window_backups = 0
        # Allocation reserve: batches of new tokens kept free in a pool an eviction
        # was asked for; 0: none. Set for a P/D prefill engine when its loop starts.
        self.reserve_ahead_batches = reserve_ahead_batches
        # New tokens of the last batches formed (``note_batch``).
        self._batch_tokens: deque[int] = deque(maxlen=_DEMAND_HISTORY_BATCHES)
        # Components an eviction was asked for: the pools that have a reserve.
        self._reserve_components: set[ComponentType] = set()
        # Pools whose reserve was given up for good (see ``free_window_ahead``).
        self._reserve_dropped: set[ComponentType] = set()
        # node id -> window tokens its victim frees, for the window reserve's
        # copies not yet acknowledged.
        self._reserve_pending: dict[int, int] = {}
        # What the reserve walks did: window victims freed and their window
        # tokens, copies issued; passes that freed victims without making room
        # in the pool (the reserve of that pool is then dropped).
        self.num_reserve_window_frees = 0
        self.num_reserve_window_tokens = 0
        self.num_reserve_copies = 0
        self.num_reserve_stuck = 0
        # Polls that found the window pool below its reserve, by how each ended
        # (``RESERVE_POLL_ENDS``): what keeps the reserve short.
        self.reserve_poll_ends = dict.fromkeys(RESERVE_POLL_ENDS, 0)
        # Ack waits that found the copy not done, and of those the ones whose
        # read was not issued yet (the wait is then for the forwards in flight).
        self.num_waits_blocked = 0
        self.num_waits_behind_forward = 0
        # Evictions, and those that waited for a copy, since ``take_eviction_marks``.
        self._evictions_marked = 0
        self._evictions_waited_marked = 0
        # Window copies whose ack was finished; the result-wait poll walks again
        # only when this moved, which is the same pass on every rank.
        self.num_acks_finished = 0
        # Whether the current result wait has walked since the last step's poll.
        self._walked_in_wait = False
        self.num_free_ahead_demotes = 0
        self.num_free_ahead_tokens = 0
        # ack id (= node id) -> tokens of a window copy not yet acked.
        self._pending: dict[int, int] = {}
        # The pending copies the SWA order issued; each order has its own cap
        # on copies in flight, keyed by whether it is the SWA order.
        self._swa_pending: set[int] = set()
        self._caps: dict[bool, int] = {False: copy_ahead_tokens, True: 0}
        self._inflight_tokens: dict[bool, int] = {False: 0, True: 0}
        # node id -> host lock receipt, held while the copied node is on device
        # and inside the window.
        self._host_locks: dict[int, DecLockRefParams] = {}
        self.num_backups = 0
        self.num_tokens = 0

    @property
    def pending_node_ids(self) -> set[int]:
        return set(self._pending)

    def owns_ack(self, ack_id: int) -> bool:
        return ack_id in self._pending

    def forget_ack(self, ack_id: int) -> None:
        # At the ack, not the next refill: the node's later synchronous backup
        # reuses the ack id and must not look like a window copy.
        tokens = self._pending.pop(ack_id, None)
        if tokens is not None:
            self._inflight_tokens[ack_id in self._swa_pending] -= tokens
            self.num_acks_finished += 1
        self._swa_pending.discard(ack_id)

    def window_ack_of(self, node_id: int) -> set[int]:
        """The window ack ``node_id`` is pending under, if any; a barrier backup
        marks only the node and unbacked ancestors below the first pending one."""
        ack_id = self._cache.tree_core.node_by_id(node_id).write_through_pending_id
        return {ack_id} if ack_id in self._pending else set()

    def wait_for_acks(self, *, window_acks: set[int] = frozenset()) -> None:
        """Finish every queued ack except those holding only window copies not
        in ``window_acks``; the step's poll reaps the rest.

        Rank-consistent: every rank queues the same acks and owns the same
        window copies, so every rank removes the same entries.
        """
        cache = self._cache
        controller = cache.cache_controller
        controller.start_writing()
        kept = []
        for ack in controller.ack_write_queue:
            if all(
                ack_id in self._pending and ack_id not in window_acks
                for ack_id in ack.node_ids
            ):
                kept.append(ack)
                continue
            if not ack.finish_event.query():
                self.num_waits_blocked += 1
                # A read the KV free fence has not issued yet waits for the
                # forwards in flight first; any other event is the copy itself.
                if not getattr(ack.finish_event, "issued", True):
                    self.num_waits_behind_forward += 1
            ack.finish_event.synchronize()
            for ack_id in ack.node_ids:
                if ack_id in cache.ongoing_write_through:
                    cache._finish_write_through_ack(ack_id)
            cache._log_write_ack_metrics(ack)
        controller.ack_write_queue.clear()
        controller.ack_write_queue.extend(kept)

    def free_device_tokens(self) -> int:
        """Full-KV tokens an allocation can take now without waiting for a forward:
        the pool's available size less the pages the KV free fence holds."""
        cache = self._cache
        available = cache._pool_available(BASE_COMPONENT_TYPE)
        allocator = cache.token_to_kv_pool_allocator
        pool = getattr(allocator, "full_attn_allocator", allocator)
        held = getattr(pool, "held_pages", None)
        if held is not None:
            available -= held.num_pages * cache.page_size
        return available

    def free_target_tokens(self) -> int:
        """Full-KV tokens ``free_ahead`` keeps free: the reserve, or a deferred host
        load-back's room when that is larger."""
        return max(self.free_ahead_tokens, self.room_demand_tokens)

    def held_device_tokens(self) -> int:
        """Full-KV tokens of free pages the KV free fence holds."""
        allocator = self._cache.token_to_kv_pool_allocator
        pool = getattr(allocator, "full_attn_allocator", allocator)
        held = getattr(pool, "held_pages", None)
        return 0 if held is None else held.num_pages * self._cache.page_size

    def host_free_tokens(self) -> int:
        """Full-KV tokens the host tier can take without evicting."""
        return self._cache.cache_controller.mem_pool_host.available_size()

    def inflight_copy_tokens(self) -> int:
        """Tokens of window copies issued and not yet acknowledged on every rank,
        both orders. The same on every rank: a copy is counted when issued and
        forgotten when its reduced ack is finished."""
        return self._inflight(swa=False) + self._inflight(swa=True)

    def standing_window_tokens(self) -> int:
        """Tokens the window may have in flight with no demand set: the caps of
        its two orders."""
        full_cap, swa_cap, _, _ = self._window_caps()
        return full_cap + swa_cap

    def demand_host_tokens(self) -> int:
        """Full-KV tokens of host room the copies the demands add would take now:
        the victims of the Full order past the standing window, inside the
        demands' window, that have no host copy and no copy in flight. Reads only.
        (The SWA order's copies are not counted; ``_keep_copied`` holds each of
        them to free host room all the same.)"""
        standing_full, _, full_cap, _ = self._window_caps()
        inflight = self._inflight(swa=False)
        beyond = standing_full - inflight
        needed = 0
        for node, covered in self._full_window(
            self._cache.tree_core, full_cap - inflight
        ):
            if (
                covered > beyond
                and not node.backuped
                and node.write_through_pending_id is None
            ):
                needed += len(node.component_data[BASE_COMPONENT_TYPE].value)
        return needed

    def wants_free_ahead(self) -> bool:
        """Whether ``free_ahead`` has a target: the reserve or a room demand."""
        return (
            self.free_target_tokens() > 0
            or self.extend_room_demand_tokens > 0
            or self.reserve_target_tokens(BASE_COMPONENT_TYPE) > 0
        )

    # ----- allocation reserve -----------------------------------------------------

    def note_batch(self, new_tokens: int) -> None:
        """A batch was formed whose own allocation takes ``new_tokens`` of each
        pool. Called on formation passes, which the ranks make together."""
        if new_tokens > 0:
            self._batch_tokens.append(int(new_tokens))

    def note_eviction(self, request_by_type: dict[ComponentType, int]) -> None:
        """An eviction was asked for these tokens: its pools get a reserve."""
        self._evictions_marked += 1
        if self.reserve_ahead_batches <= 0:
            return
        for component_type, tokens in request_by_type.items():
            if (
                tokens > 0
                and component_type in (BASE_COMPONENT_TYPE, ComponentType.SWA)
                and component_type not in self._reserve_dropped
            ):
                self._reserve_components.add(component_type)

    def take_eviction_marks(self) -> tuple[int, int]:
        """(evictions, evictions that waited for a copy) since the last call."""
        marks = (self._evictions_marked, self._evictions_waited_marked)
        self._evictions_marked = 0
        self._evictions_waited_marked = 0
        return marks

    def reserve_target_tokens(self, component_type: ComponentType) -> int:
        """Tokens of ``component_type``'s pool the allocation reserve keeps free:
        ``reserve_ahead_batches`` batches of the largest recent batch, once an
        eviction was asked for that pool; 0 before, and with no reserve."""
        if (
            self.reserve_ahead_batches <= 0
            or component_type not in self._reserve_components
            or not self._batch_tokens
        ):
            return 0
        return self.reserve_ahead_batches * max(self._batch_tokens)

    def reserve_levels(self) -> tuple[int, int, int, int]:
        """(Full target, Full tokens available, window target, window tokens
        available) of the allocation reserve; a pool without a reserve reads 0, 0."""
        cache = self._cache
        levels = []
        for component_type in (BASE_COMPONENT_TYPE, ComponentType.SWA):
            target = self.reserve_target_tokens(component_type)
            levels += [
                target,
                cache._pool_available(component_type) if target > 0 else 0,
            ]
        return tuple(levels)

    def _window_reserve_supported(self) -> bool:
        cache = self._cache
        core = cache.tree_core
        return (
            cache.is_swa_enabled
            and core.has_swa_host_pool
            and ComponentType.SWA in cache.window_slots()
            # The walk mirrored below starts at the LRU end; a session-ordered
            # walk does not.
            and not core.session_orders_device
        )

    def _window_walk_copies_first(self, node: UnifiedTreeNode) -> bool:
        """Whether the window (SWA) device walk would back ``node`` up, and wait,
        before it frees the node's window slice: the tests of
        ``SWAComponent._evict_device_next_node`` and, for a leaf it collapses, of
        the leaf eviction."""
        cache = self._cache
        core: UnifiedTreeCore = cache.tree_core
        ct = ComponentType.SWA
        if node in core.evictable_device_leaves:
            return (
                not node.backuped
                or node.write_through_pending_id is not None
                or core.needs_incremental_component_backup(node.id)
                or any(cd.lock_ref > 0 for cd in node.component_data)
            )
        swa = cache.components[ct]
        return bool(
            core.enable_hicache
            and core.is_write_back
            and node.component_data[ct].host_value is None
            and swa._walk_backs_up(node)
            and node.component_data[BASE_COMPONENT_TYPE].value is not None
            and swa._collect_unbacked_swa_nodes(node)
        )

    def free_window_ahead(self) -> int:
        """Keep the window pool's allocation reserve: free the next victims of the
        window (SWA) walk that need no copy, issue (without waiting) the copies of
        those that do; the window tokens freed. See the module docstring."""
        cache = self._cache
        ct = ComponentType.SWA
        target = self.reserve_target_tokens(ct)
        if (
            target <= 0
            or cache.disable
            or cache.cache_controller is None
            or not cache.is_write_back
            or not self._window_reserve_supported()
        ):
            return 0
        self._prune_acked()
        self._reserve_pending = {
            node_id: tokens
            for node_id, tokens in self._reserve_pending.items()
            if node_id in self._pending
        }
        available = cache._pool_available(ct)
        shortfall = target - available - sum(self._reserve_pending.values())
        if shortfall <= 0:
            if available < target:
                self.reserve_poll_ends["on_its_way"] += 1
            return 0
        end = "covered"
        core: UnifiedTreeCore = cache.tree_core
        swa = cache.components[ct]
        lru = core.lru_lists[ct]
        tracker = {component: 0 for component in cache.tree_components}
        freed_victims = 0
        caps = self._caps
        # No cap on these copies in flight: the next allocations' evictions would
        # make each of them, and the reserve's shortfall bounds them.
        self._caps = {False: caps[False], True: math.inf}
        try:
            while shortfall > 0:
                # The walk's next victim: the least recently used unlocked node.
                node = lru.get_lru_no_lock()
                if node is None or node.write_through_pending_id is not None:
                    # Nothing evictable; or a copy in flight the walk does not
                    # pass (its lock does not cover the window): left alone.
                    end = "no_victim" if node is None else "copy_in_flight"
                    break
                # Read before a copy commits a host value.
                tokens = swa.reclaimable_value_len(node)
                if self._window_walk_copies_first(node):
                    self._keep_copied(node, swa=True)
                    if node.id not in self._pending:
                        # No copy could be issued (no host room, a stale window,
                        # a lock): the victim's own eviction deals with it.
                        end = "copy_not_issued"
                        break
                    # Locked until its ack: the walk passes it from now on.
                    self._reserve_pending[node.id] = tokens
                    self.num_reserve_copies += 1
                    shortfall -= tokens
                    continue
                before = tracker[ct]
                # One step of the eviction's own walk, which starts at ``node``.
                core.evict_device_start(ct, before + max(tokens, 1))
                try:
                    node_id, _ = cache._evict_device_next_node(ct, tracker)
                    if node_id is not None:
                        backup_kv = cache._evict_device_leaf(node_id, tracker)
                        assert backup_kv is None, (
                            f"reserve victim {node_id} needs a copy"
                        )
                finally:
                    core.evict_device_end(ct)
                took = tracker[ct] - before
                if took <= 0:
                    end = "nothing_freed"
                    break
                freed_victims += 1
                shortfall -= took
        finally:
            self._caps = caps
        self.reserve_poll_ends[end] += 1
        freed = tracker[ct]
        self.num_reserve_window_frees += freed_victims
        self.num_reserve_window_tokens += freed
        if freed > 0 and cache._pool_available(ct) <= available:
            # The victims left and the pool has no more room: what it is short of
            # is not what this walk frees. Leave that pool to its own evictions.
            self._reserve_components.discard(ct)
            self._reserve_dropped.add(ct)
            self.num_reserve_stuck += 1
        return freed

    def land_issued_reserve_copies(self) -> None:
        """Before an eviction walks: finish the window reserve's copies whose
        device read is already issued. The wait is for the copy alone (a read the
        KV free fence still holds behind a forward is left alone), and the
        victims it unlocks are the next the walk takes. Every rank issued the
        same reads at the same points of its loop, so every rank waits for the
        same acks."""
        if not self._reserve_pending:
            return
        issued = {
            ack_id
            for ack in self._cache.cache_controller.ack_write_queue
            if getattr(ack.finish_event, "issued", True)
            for ack_id in ack.node_ids
            if ack_id in self._reserve_pending and ack_id in self._pending
        }
        if issued:
            self.wait_for_acks(window_acks=issued)

    def _free_ahead_shortfall(self) -> int:
        """Full-KV tokens ``free_ahead`` still has to free: for the reserve and a
        host load-back's room, against free pages the fence does not hold; for a
        prefill extend's room, against free pages, held or not."""
        free = self.free_device_tokens()
        return max(
            self.free_target_tokens() - free,
            # The allocation reserve is room for prefill extends too.
            max(
                self.extend_room_demand_tokens,
                self.reserve_target_tokens(BASE_COMPONENT_TYPE),
            )
            - free
            - self.held_device_tokens(),
        )

    def _extend_window_tokens(self) -> int:
        """Full-KV tokens still to be freed for the prefill extends asked for."""
        return (
            self.extend_room_demand_tokens
            + self.extend_copy_demand_tokens
            - self.free_device_tokens()
            - self.held_device_tokens()
        )

    def _ready_to_demote(self, node: UnifiedTreeNode) -> bool:
        """Whether ``node`` can leave the device with no copy and no wait, into pages
        that are free at once."""
        cache = self._cache
        if (
            not node.backuped
            # A copy that still reads the node's device slots; cleared only by the
            # rank-consistent ack.
            or node.write_through_pending_id is not None
            or cache.tree_core.needs_incremental_component_backup(node.id)
            # The walk offers unlocked nodes only; never demote under a lock.
            or any(cd.lock_ref > 0 for cd in node.component_data)
        ):
            return False
        fence = getattr(cache.token_to_kv_pool_allocator, "kv_free_fence", None)
        return fence is None or fence.no_running_forward_writes(node.write_horizon)

    def free_ahead(self) -> int:
        """Demote the next eviction victims that are ready, in eviction order, until
        ``free_target_tokens`` are free; the Full tokens demoted. See the module
        docstring for the rules."""
        cache = self._cache
        if (
            not self.wants_free_ahead()
            or cache.disable
            or cache.cache_controller is None
        ):
            return 0
        ct = BASE_COMPONENT_TYPE
        shortfall = self._free_ahead_shortfall()
        if shortfall <= 0:
            return 0
        core: UnifiedTreeCore = cache.tree_core
        tracker = {component: 0 for component in cache.tree_components}
        demoted = 0
        # The eviction's own walk, so the victims and their order are the eviction's.
        core.evict_device_start(ct, shortfall)
        try:
            while tracker[ct] < shortfall:
                node_id, _ = cache._evict_device_next_node(ct, tracker)
                if node_id is None:
                    break
                if not self._ready_to_demote(core.node_by_id(node_id)):
                    # The eviction would copy this victim, or wait for it, before
                    # any later one: stop, so the order is kept.
                    break
                backup_kv = cache._evict_device_leaf(node_id, tracker)
                assert backup_kv is None, f"free-ahead victim {node_id} needs a copy"
                demoted += 1
        finally:
            core.evict_device_end(ct)
        self.num_free_ahead_demotes += demoted
        self.num_free_ahead_tokens += tracker[ct]
        return tracker[ct]

    def refill(self) -> None:
        """Keep the victims inside the window copied to host and pinned."""
        cache = self._cache
        if cache.disable or cache.cache_controller is None:
            return
        # Before the walk, so this step's copies can take the freed host slots.
        self._release_host_locks(window=None)
        core: UnifiedTreeCore = cache.tree_core
        standing_full, standing_swa, full_cap, swa_cap = self._window_caps()
        self._prune_acked()
        window: set[int] = set()
        # Copies in flight are locked, so neither walk sees them: subtract them.
        self._caps = {False: full_cap, True: swa_cap}
        full_inflight = self._inflight(swa=False)
        full_budget = self._caps[False] - full_inflight
        if full_budget > 0:
            self._cover_full(
                core=core,
                budget=full_budget,
                window=window,
                # Past the standing window a copy is a demand's: see the module
                # docstring (host-sparing demands).
                spare_host_beyond=(
                    standing_full - full_inflight if self.demand_spares_host else None
                ),
            )
        swa_inflight = self._inflight(swa=True)
        swa_budget = self._caps[True] - swa_inflight
        if swa_budget > 0:
            self._cover_swa(
                core=core,
                budget=swa_budget,
                window=window,
                spare_host_beyond=(
                    standing_swa - swa_inflight if self.demand_spares_host else None
                ),
            )
        self._release_host_locks(window=window)

    def _window_caps(self) -> tuple[int, int, int, int]:
        """(Full cap, SWA cap) of the standing window, then of the window the
        demands size: the tokens each order may have copied ahead."""
        cache = self._cache
        # The SWA order gets either its own configured share or a reserved
        # fraction of the Full window whenever many leaves are evictable.
        full_cap = self.copy_ahead_tokens
        swa_cap = 0
        if cache.is_swa_enabled and cache.tree_core.has_swa_host_pool:
            if self.swa_copy_ahead_tokens is None:
                swa_cap = self.copy_ahead_tokens // _SWA_WINDOW_DIVISOR
                full_cap = self.copy_ahead_tokens - swa_cap
            else:
                swa_cap = self.swa_copy_ahead_tokens
        standing_full, standing_swa = full_cap, swa_cap
        if self.room_demand_tokens > 0:
            # The victims a deferred host load-back still needs gone are copied
            # now, whatever the window's size: its eviction would copy them at
            # once too, and wait.
            full_cap = max(
                full_cap, self.room_demand_tokens - self.free_device_tokens()
            )
        if self.extend_room_demand_tokens > 0 or self.extend_copy_demand_tokens > 0:
            # Likewise the victims the prefill extends asked for still need gone.
            # Their evictions take the window (SWA) order too (the unified pool
            # evicts the internal window tail first), so that order's window, when
            # it has one, covers the same tokens: an upper bound for either order.
            extend_window = self._extend_window_tokens()
            full_cap = max(full_cap, extend_window)
            if swa_cap > 0:
                swa_cap = max(swa_cap, extend_window)
        reserve = self.reserve_target_tokens(BASE_COMPONENT_TYPE)
        if reserve > 0:
            # The victims the Full reserve still needs gone are copied now.
            full_cap = max(
                full_cap,
                reserve - self.free_device_tokens() - self.held_device_tokens(),
            )
        return standing_full, standing_swa, full_cap, swa_cap

    def copy_before_window_eviction(self, swa_tokens: int) -> set[int]:
        """Issue, without waiting, the host copies of the victims a window (SWA)
        device eviction of ``swa_tokens`` is about to take and would back up one
        at a time; the ack ids of the copies issued. Each is a window copy: the
        node is locked until its ack, so nothing frees its pages before then."""
        cache = self._cache
        core: UnifiedTreeCore = cache.tree_core
        if (
            swa_tokens <= 0
            or cache.disable
            or cache.cache_controller is None
            or not (cache.is_swa_enabled and core.has_swa_host_pool)
        ):
            return set()
        self._prune_acked()
        before = set(self._pending)
        caps = self._caps
        # No cap on these copies in flight: the eviction would make each of them
        # now, and the walk's own budget bounds them.
        self._caps = {False: caps[False], True: math.inf}
        try:
            self._cover_swa(
                core=core, budget=swa_tokens, window=set(), for_eviction=True
            )
        finally:
            self._caps = caps
        return set(self._pending) - before

    def _release_host_locks(self, *, window: Optional[set[int]]) -> None:
        """Unpin copies whose node left the device and, given the walked
        ``window``, landed copies whose node is outside it."""
        core = self._cache.tree_core
        for node_id, params in list(self._host_locks.items()):
            try:
                node = core.node_by_id(node_id)
            except KeyError:
                del self._host_locks[node_id]
                continue
            outside = (
                window is not None
                and node_id not in window
                and node_id not in self._pending
            )
            if node.evicted or outside:
                self._cache.dec_host_lock_ref(node_id, params)
                del self._host_locks[node_id]

    def _prune_acked(self) -> None:
        ongoing = self._cache.ongoing_write_through
        for ack_id in [a for a in self._pending if a not in ongoing]:
            self.forget_ack(ack_id)

    def _inflight(self, *, swa: bool) -> int:
        return self._inflight_tokens[swa]

    def _cover_full(
        self,
        *,
        core: UnifiedTreeCore,
        budget: int,
        window: set[int],
        spare_host_beyond: Optional[int] = None,
    ) -> None:
        for node, covered in self._full_window(core, budget):
            window.add(node.id)
            self._keep_copied(
                node,
                swa=False,
                evict_host=spare_host_beyond is None or covered <= spare_host_beyond,
            )

    def _full_window(self, core: UnifiedTreeCore, budget: int):
        """The victims of the Full device order inside a window of ``budget``
        tokens, each with the tokens covered up to and including it. A parent is
        offered after the caller has handled its last device child."""
        full = self._cache.components[BASE_COMPONENT_TYPE]
        # The device walk's key, which skips session coverage when it is host-only.
        priority = full._device_eviction_key
        heap = [(priority(n), n) for n in core.evictable_device_leaves]
        heapq.heapify(heap)
        taken: set[int] = set()
        covered = 0
        while heap and covered < budget:
            _, node = heapq.heappop(heap)
            if node.id in taken:
                continue
            taken.add(node.id)
            value = node.component_data[BASE_COMPONENT_TYPE].value
            if value is None:
                continue
            covered += len(value)
            if covered > budget:
                # Crossing the window's end: left to the synchronous backup.
                break
            yield node, covered
            # The parent is the next victim once its last device child is gone.
            parent = node.parent
            if (
                parent is not None
                and parent is not core.root_node
                and not parent.evicted
                and all(cd.lock_ref == 0 for cd in parent.component_data)
                and all(
                    child.id in taken
                    or child.component_data[BASE_COMPONENT_TYPE].value is None
                    for child in parent.children.values()
                )
            ):
                heapq.heappush(heap, (priority(parent), parent))

    def _cover_swa(
        self,
        *,
        core: UnifiedTreeCore,
        budget: int,
        window: set[int],
        for_eviction: bool = False,
        spare_host_beyond: Optional[int] = None,
    ) -> None:
        # Mirrors SWAComponent._evict_device_next_node. Copied or pinned nodes
        # count Full tokens; the rest, and candidates too large to fit, count SWA.
        # ``for_eviction``: the walk of an eviction of ``budget`` window tokens
        # that is about to run. It counts what that walk counts (the window
        # tokens each victim frees), takes the victim that crosses the request,
        # and copies only what that walk would back up before freeing.
        ct = ComponentType.SWA
        swa = self._cache.components[ct]
        lru = core.lru_lists[ct]
        covered = 0
        node = lru.get_lru_no_lock()
        while node is not None and covered < budget:
            cd = node.component_data[ct]
            full_value = node.component_data[BASE_COMPONENT_TYPE].value
            if for_eviction:
                if cd.value is not None:
                    # Read before the copy: the copy commits a host value.
                    covered += swa.reclaimable_value_len(node)
                    if full_value is not None and (
                        # A leaf the walk collapses is backed up like any leaf.
                        node in core.evictable_device_leaves
                        # An internal node is backed up before its tombstone.
                        or (cd.host_value is None and swa._walk_backs_up(node))
                    ):
                        window.add(node.id)
                        self._keep_copied(node, swa=True)
            elif cd.value is not None and full_value is not None:
                # The eviction backs up an internal node only for a window it would copy.
                # SGLANG_HICACHE_SWA_BACKUP_BACKED_NODES: a backed-up node with a needed
                # device-only window slice is a candidate too, and its copy is that
                # slice alone.
                window_only = (
                    core.swa_backup_backed_nodes
                    and cd.host_value is None
                    and node.backuped
                    and swa._window_slice_needed(node)
                )
                candidate = (
                    node in core.evictable_device_leaves
                    or node.id in self._host_locks
                    or (
                        cd.host_value is None
                        and not node.backuped
                        and swa.needs_incremental_backup(node)
                    )
                    or window_only
                )
                cost = len(cd.value) if window_only else len(full_value)
                if candidate and covered + cost <= budget:
                    covered += cost
                    window.add(node.id)
                    self._keep_copied(
                        node,
                        swa=True,
                        evict_host=(
                            spare_host_beyond is None or covered <= spare_host_beyond
                        ),
                    )
                else:
                    covered += len(cd.value)
            node = lru.get_prev_no_lock(node)

    def _keep_copied(
        self, node: UnifiedTreeNode, *, swa: bool, evict_host: bool = True
    ) -> None:
        """Pin ``node``'s host copy, copying it first if its Full KV or any auxiliary
        component state is missing from host and the order's copies in flight stay
        within its cap. ``evict_host`` False: the copy is issued only into free
        host room."""
        if node.write_through_pending_id is not None:
            return
        cache = self._cache
        needs_full = not node.backuped
        # A backed-up victim whose SWA slice is on device only: its eviction would
        # otherwise run that backup synchronously.
        needs_incremental = (
            not needs_full
            and cache.tree_core.needs_incremental_component_backup(node.id)
        )
        if node.id in self._host_locks and not needs_incremental:
            return
        if needs_full or needs_incremental:
            # A stale window's Full copy would carry no SWA, and once a match revives
            # it, its eviction skips backuped nodes; the eviction backs it up instead.
            if (
                needs_full
                and cache.is_swa_enabled
                and cache.tree_core.has_swa_host_pool
                and cache.tree_core.lru_lists[ComponentType.SWA].skips_host_backup(node)
            ):
                return
            full_tokens = len(node.component_data[BASE_COMPONENT_TYPE].value)
            if self._inflight(swa=swa) + full_tokens > self._caps[swa]:
                if node.backuped and node.id not in self._host_locks:
                    self._host_locks[node.id] = self._pin_full_host(node)
                return
            if not evict_host and not self._host_has_room(
                node, full_tokens if needs_full else 0
            ):
                # A demand's copy the host tier has no free room for: making
                # the room would evict a host prefix. The victim's own eviction
                # backs it up, as it would with no demand.
                self.num_copies_spared += 1
                if node.backuped and node.id not in self._host_locks:
                    self._host_locks[node.id] = self._pin_full_host(node)
                return
            swa_tokens = 0
            if cache.is_swa_enabled and cache.tree_core.has_swa_host_pool:
                swa_tokens = self._reserve_swa_host(node)
            # Locked until the ack, like a write-through backup, so no eviction
            # frees pages the DMA still reads; the ack releases the lock.
            written = cache._execute_and_commit_kv_backup(
                BackupKV(node_ids=[node.id]), write_back=False
            )
            if written is None:
                self.num_host_full += 1
            if written is None or node.id not in cache.ongoing_write_through:
                # Nothing queued (no host room, or nothing left to copy): keep the
                # Full pin so the copy is retried on a later refill.
                if node.backuped and node.id not in self._host_locks:
                    self._host_locks[node.id] = self._pin_full_host(node)
                return
            # An incremental backup writes 0 Full tokens, but its pending ack locks
            # the node's Full device slots until it lands: count them against the cap.
            inflight_tokens = written if written > 0 else full_tokens
            self._pending[node.id] = inflight_tokens
            self._inflight_tokens[swa] += inflight_tokens
            if swa:
                self._swa_pending.add(node.id)
            self.num_backups += 1
            self.num_tokens += (
                written
                if written > 0
                else (swa_tokens if isinstance(swa_tokens, int) else 0)
            )
        # Pinned while in the window: host pressure must not reclaim a copy the
        # next eviction is about to need.
        if node.id not in self._host_locks:
            self._host_locks[node.id] = self._pin_full_host(node)

    def _pin_full_host(self, node: UnifiedTreeNode) -> DecLockRefParams:
        # Full only: an SWA host lock would hold a window of ancestors off the
        # SWA host LRU and steer SWA host eviction onto host leaves.
        core = self._cache.tree_core
        result = IncLockRefResult(
            node_id=node.id,
            skipped_lock_components=tuple(
                c.component_type
                for c in core.components
                if c.component_type != BASE_COMPONENT_TYPE
            ),
        )
        full = self._cache.components[BASE_COMPONENT_TYPE]
        return full.acquire_component_lock(
            node=node, result=result, lock_host=True
        ).to_dec_params()

    def _host_has_room(self, node: UnifiedTreeNode, full_tokens: int) -> bool:
        """Whether the host tier takes a backup of ``node`` that writes
        ``full_tokens`` of Full KV, and its unbacked window slices, into room
        that is free now."""
        cache = self._cache
        if full_tokens > self.host_free_tokens():
            return False
        if cache.is_swa_enabled and cache.tree_core.has_swa_host_pool:
            pool = cache.host_pool_group.get_pool(PoolName.SWA)
            if pool is not None and pool.available_size() < self._unbacked_swa_tokens(
                node
            ):
                return False
        return True

    def _unbacked_swa_tokens(self, node: UnifiedTreeNode) -> int:
        """Window tokens ``node``'s backup copies to host."""
        swa = self._cache.components[ComponentType.SWA]
        return sum(
            len(n.component_data[ComponentType.SWA].value)
            for n in swa._collect_unbacked_swa_nodes(node)
        )

    def _reserve_swa_host(self, node: UnifiedTreeNode) -> int:
        """Make host room for the SWA slices ``node``'s backup copies; their tokens."""
        cache = self._cache
        needed = self._unbacked_swa_tokens(node)
        pool = cache.host_pool_group.get_pool(PoolName.SWA)
        if needed and pool is not None and pool.available_size() < needed:
            cache.evict_host(num_tokens=needed, component_type=ComponentType.SWA)
        return needed


def resolve_free_ahead_tokens(*, page_size: int) -> int:
    tokens = tpu_envs.SGLANG_TPU_HICACHE_FREE_AHEAD.get()
    if tokens is None or tokens <= 0:
        return 0
    return -(-tokens // page_size) * page_size


def attach_copy_ahead(
    *, cache: UnifiedRadixCache, chunked_prefill_size: Optional[int]
) -> None:
    """Give a TPU DMA write_back cache a copy-ahead window; others get None."""
    from sglang_tpu.tpu_dma_hybrid_cache_controller import TpuDMAHybridCacheController

    cache._write_back_copy_ahead = None
    controller = cache.cache_controller
    if (
        not isinstance(controller, TpuDMAHybridCacheController)
        or controller.write_policy != "write_back"
        or cache.host_memory_mode != "cache"
    ):
        return
    from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeCore

    if cache.pp_size > 1 or not isinstance(cache.tree_core, UnifiedTreeCore):
        logger.warning(
            "HiCache write_back copy-ahead needs the Python tree core and no "
            "pipeline parallelism; evictions back up their victims synchronously."
        )
        return
    copy_ahead_tokens = resolve_copy_ahead_tokens(
        chunked_prefill_size=chunked_prefill_size, page_size=cache.page_size
    )
    if copy_ahead_tokens <= 0:
        logger.info(
            "HiCache write_back copy-ahead off: evictions back up synchronously."
        )
        return
    from sglang_tpu.unified_kv_pool import TpuUnifiedSWATokenToKVPoolAllocator

    is_unified = isinstance(
        cache.token_to_kv_pool_allocator, TpuUnifiedSWATokenToKVPoolAllocator
    )
    swa_copy_ahead_tokens = (
        resolve_swa_copy_ahead_tokens(
            is_unified_pool=is_unified, page_size=cache.page_size
        )
        if cache.is_swa_enabled
        else None
    )
    free_ahead_tokens = resolve_free_ahead_tokens(page_size=cache.page_size)
    cache._write_back_copy_ahead = WriteBackCopyAhead(
        cache=cache,
        copy_ahead_tokens=copy_ahead_tokens,
        swa_copy_ahead_tokens=swa_copy_ahead_tokens,
        free_ahead_tokens=free_ahead_tokens,
    )
    logger.info(
        "HiCache write_back copy-ahead: %d tokens copied to host ahead of eviction.",
        copy_ahead_tokens,
    )
    if free_ahead_tokens > 0:
        logger.info(
            "HiCache write_back free-ahead: acked victims are demoted while fewer "
            "than %d device tokens are free.",
            free_ahead_tokens,
        )


def _evict_components_batching_window_backups(
    cache: UnifiedRadixCache,
    request_by_type: dict[ComponentType, int],
    tracker: dict[ComponentType, int],
    demand: Optional[dict[ComponentType, int]],
) -> None:
    """``cache._evict_components`` with the window (SWA) walk's backups issued
    together and waited for once. See the module docstring."""
    copy_ahead: WriteBackCopyAhead = cache._write_back_copy_ahead
    ct = ComponentType.SWA
    components = list(cache.tree_components)
    request = request_by_type.get(ct, 0)
    if (
        request <= 0
        or ct not in cache.window_slots()
        # The window walk must be the last one the request runs, so that the
        # walks before it can run first, in their order, and nothing after it
        # is reordered.
        or any(
            request_by_type.get(c, 0) > 0
            for c in components[components.index(ct) + 1 :]
        )
    ):
        cache._evict_components(request_by_type, tracker, demand=demand)
        return
    others = {c: 0 if c == ct else n for c, n in request_by_type.items()}
    if any(n > 0 for n in others.values()):
        # A walk with a zero request is skipped: these are the walks of the one
        # call, in its order, on the same tracker.
        cache._evict_components(others, tracker, demand=demand)
    # What the window walk still has to free: its doneness tests, read now.
    need = request - tracker[ct]
    if demand is not None and ct in demand:
        need = min(need, demand[ct] - cache._pool_available(ct))
    if 0 < need <= cache.tree_core.component_evictable_size(ct):
        issued = copy_ahead.copy_before_window_eviction(need)
        if issued:
            # One wait for all of them (it submits what is queued first): each
            # ack is finished, and its node unlocked, before the walk below can
            # reach the node.
            copy_ahead.wait_for_acks(window_acks=issued)
            copy_ahead.num_batched_window_waits += 1
            copy_ahead.num_batched_window_backups += len(issued)
    only = {c: n if c == ct else 0 for c, n in request_by_type.items()}
    cache._evict_components(only, tracker, demand=demand)


def evict_with_copy_ahead(
    cache: UnifiedRadixCache,
    params: EvictParams,
    *,
    demand: Optional[dict[ComponentType, int]] = None,
    satisfied: Optional[Callable[[], bool]] = None,
) -> EvictResult:
    if cache.disable:
        return EvictResult()
    start_time = time.perf_counter()
    tracker = {ct: 0 for ct in cache.tree_components}
    request_by_type = cache._evict_request_by_type(params)
    copy_ahead = cache._write_back_copy_ahead
    copy_ahead.note_eviction(request_by_type)
    waits_blocked = copy_ahead.num_waits_blocked
    # The reserve's copies already being read: their victims are the walk's next.
    copy_ahead.land_issued_reserve_copies()
    # Batched only while the policy is still write_back (a storage backend
    # attached at runtime may change it): the walk's own backups otherwise.
    if copy_ahead.batch_window_backups and satisfied is None and cache.is_write_back:
        _evict_components_batching_window_backups(
            cache, request_by_type, tracker, demand
        )
    else:
        cache._evict_components(
            request_by_type, tracker, demand=demand, satisfied=satisfied
        )
    # Short behind window copies' locks would retract a request: wait for them
    # once and walk again with the same request (the tracker is cumulative).
    if copy_ahead.pending_node_ids and _is_short(
        cache, request_by_type, tracker, demand, satisfied
    ):
        copy_ahead.wait_for_acks(window_acks=copy_ahead.pending_node_ids)
        cache._evict_components(
            request_by_type, tracker, demand=demand, satisfied=satisfied
        )
    if copy_ahead.num_waits_blocked > waits_blocked:
        copy_ahead._evictions_waited_marked += 1
    cache.update_eviction_metrics(tracker[BASE_COMPONENT_TYPE], start_time)
    return EvictResult(
        num_tokens_evicted=tracker[BASE_COMPONENT_TYPE],
        mamba_num_evicted=tracker.get(cache.slot_id(TREE_STATE), 0),
        window_num_tokens_evicted={
            name: tracker.get(ct, 0)
            for ct, name in cache._window_sub_pools_by_slot().items()
        },
    )


def _is_short(
    cache: UnifiedRadixCache,
    request_by_type: dict[ComponentType, int],
    tracker: dict[ComponentType, int],
    demand: Optional[dict[ComponentType, int]],
    satisfied: Optional[Callable[[], bool]],
) -> bool:
    if satisfied is not None and satisfied():
        return False
    for component_type in cache.tree_components:
        requested = request_by_type.get(component_type, 0)
        if requested <= 0 or tracker.get(component_type, 0) >= requested:
            continue
        if (
            demand is not None
            and component_type in demand
            and cache._pool_available(component_type) >= demand[component_type]
        ):
            continue
        return True
    return False


def install(cache_cls: Optional[type] = None) -> None:
    """Wrap ``UnifiedRadixCache`` so TPU DMA write_back caches copy ahead."""
    if cache_cls is None:
        from sglang.srt.mem_cache.unified_radix_cache import (
            UnifiedRadixCache as cache_cls,
        )

    orig_init_hicache = cache_cls.init_hicache
    if getattr(orig_init_hicache, "_tpu_write_back_copy_ahead", False):
        return
    orig_evict = cache_cls._evict
    orig_check_hicache_events = cache_cls.check_hicache_events
    orig_finish_ack = cache_cls._finish_write_through_ack
    orig_writing_check = cache_cls.writing_check
    orig_backup_node_for_write_back = cache_cls.backup_node_for_write_back

    def init_hicache(self, server_args, params):
        orig_init_hicache(self, server_args, params)
        attach_copy_ahead(
            cache=self, chunked_prefill_size=server_args.chunked_prefill_size
        )

    def _evict(
        self, params: EvictParams, *, demand=None, satisfied=None
    ) -> EvictResult:
        if self._write_back_copy_ahead is None:
            return orig_evict(self, params, demand=demand, satisfied=satisfied)
        return evict_with_copy_ahead(self, params, demand=demand, satisfied=satisfied)

    def check_hicache_events(self):
        orig_check_hicache_events(self)
        copy_ahead = self._write_back_copy_ahead
        if copy_ahead is not None:
            if copy_ahead.wants_free_ahead():
                # After the poll above finished the acks every rank has, and before
                # the refill, which then covers the victims behind the demoted ones.
                copy_ahead._walked_in_wait = False
                copy_ahead.free_ahead()
            # The window pool's allocation reserve, after the Full one: a Full
            # victim that left took its window slice with it.
            copy_ahead.free_window_ahead()
            copy_ahead.refill()
            # Submit now, not at the end of the step: the copy lands a forward earlier.
            self.flush_pending_backups()

    def poll_free_ahead_while_waiting(self):
        """One pass of the P/D prefill's result wait under free-ahead: the step's
        poll (which reaps the acks every rank has), then demote and refill on the
        wait's first pass and whenever a window copy was acked since. Every rank
        makes the same passes and reaps the same acks, so every rank walks on the
        same passes."""
        copy_ahead = self._write_back_copy_ahead
        if copy_ahead is None or copy_ahead.free_ahead_tokens <= 0:
            return
        finished = copy_ahead.num_acks_finished
        orig_check_hicache_events(self)
        if copy_ahead._walked_in_wait and copy_ahead.num_acks_finished == finished:
            return
        copy_ahead._walked_in_wait = True
        copy_ahead.free_ahead()
        copy_ahead.free_window_ahead()
        copy_ahead.refill()
        self.flush_pending_backups()

    def _finish_write_through_ack(self, ack_id):
        copy_ahead = self._write_back_copy_ahead
        if copy_ahead is None or not copy_ahead.owns_ack(ack_id):
            return orig_finish_ack(self, ack_id)
        # The lock release stamps the victim's path as just written, which
        # would hold its pages behind the in-flight forward once demoted and
        # make the next host reload wait for the device. The copy wrote
        # nothing, so the horizon stays where it was.
        saved = []
        node = self.tree_core.node_by_id(ack_id)
        while node is not None:
            saved.append((node, node.write_horizon))
            node = node.parent
        orig_finish_ack(self, ack_id)
        for node, horizon in saved:
            node.write_horizon = horizon
        copy_ahead.forget_ack(ack_id)

    def writing_check(self, write_back=False, finish_count=None):
        copy_ahead = self._write_back_copy_ahead
        if not write_back or copy_ahead is None:
            return orig_writing_check(self, write_back, finish_count)
        # A synchronous write_back wait skips the window's copies.
        copy_ahead.wait_for_acks()

    def backup_node_for_write_back(self, node_id):
        copy_ahead = self._write_back_copy_ahead
        if copy_ahead is None:
            return orig_backup_node_for_write_back(self, node_id)
        # Upstream drains every ack first in case one already covers this node;
        # of the window copies, only the node's own can.
        copy_ahead.wait_for_acks(window_acks=copy_ahead.window_ack_of(node_id))
        written = self._execute_and_commit_kv_backup(
            BackupKV(node_ids=[node_id]), write_back=True
        )
        if written is None:
            return False
        copy_ahead.wait_for_acks()
        return True

    init_hicache._tpu_write_back_copy_ahead = True
    # Caches that never attach HiCache keep the class default.
    cache_cls._write_back_copy_ahead = None
    cache_cls.init_hicache = init_hicache
    cache_cls._evict = _evict
    cache_cls.check_hicache_events = check_hicache_events
    cache_cls.poll_free_ahead_while_waiting = poll_free_ahead_while_waiting
    cache_cls._finish_write_through_ack = _finish_write_through_ack
    cache_cls.writing_check = writing_check
    cache_cls.backup_node_for_write_back = backup_node_for_write_back
