"""Locality of FULL leaves on a decode that serves its own prompts in HBM."""

from __future__ import annotations

import heapq
from typing import TYPE_CHECKING

from sglang.srt.mem_cache.evict_policy import LRUStrategy

if TYPE_CHECKING:
    from sglang.srt.mem_cache.unified_cache.components.full import FullComponent
    from sglang_tpu.disaggregation.decode_dram_offload.offload_trace import Tracer


# Limit both the search and how much other memory one cold leaf may displace.
_CANDIDATES = 4


class DecodeLeafOrder:
    """Resolve an oversize LRU choice inside the FULL walk's own cold end.

    This decode has no local backing copy. Dropping a large branch to get a
    few pages can cost a whole new P/D transfer. Preserve the walk's order
    until the next victim would exceed the remaining demand. Compare in the
    allocator's units, never in prompt tokens or raw lengths of tensors.
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        # Never retain a node, its tensor or its ancestors across calls.
        self.target = None
        self._oldest = None
        self._displaced = 0

    def select(self, component: FullComponent, tracker: dict, tracer: Tracer | None):
        tree = component.tree_core
        first = component._evict_device_last_node
        heap = component._evict_device_heap
        if (
            not heap
            or not tree.is_write_back
            or type(tree.eviction_strategy) is not LRUStrategy
            or tree.enable_session_radix_cache
            or tree.joint_lru is not None
            or first.backuped
            or first.children
        ):
            return first.id

        if self.target is None:
            need = (
                component._evict_device_request_cnt - tracker[component.component_type]
            )
        else:
            need = self.target - component.cache._pool_available(
                component.component_type
            )
        size = component.reclaimable_value_len(first)
        if size <= need or need <= 0:
            return first.id

        # A stream of one-page deficits can rebuild the whole heap on
        # every allocation. Use one candidate-width share of the current
        # reclaimable slots per leaf as a preference, rounded down to a
        # whole page. Never raise the allocator request or prolong the walk.
        leaves = len(tree.evictable_device_leaves)
        page = tree.page_size
        floor = (
            tree.full_evictable_size() // (max(1, leaves) * page * _CANDIDATES) * page
        )
        goal = max(need, floor)
        if size <= goal:
            return first.id

        best = first
        chosen = size
        held = []
        while heap and len(held) < _CANDIDATES - 1:
            entry = heapq.heappop(heap)
            node = entry[1]
            if not tree._is_device_walk_candidate(node):
                continue  # Same stale-entry check as the enclosing walk.
            held.append(entry)
            if node.children or node.backuped:
                break
            other = component.reclaimable_value_len(node)
            if other > 0 and abs(other - goal) < abs(chosen - goal):
                best, chosen = node, other
                if other == goal:
                    break

        if best is not first:
            # Charge actual slots rather than counting eviction attempts.
            # A long sequence of one-page allocations still ages the oldest leaf.
            stamp = (first.id, first.last_access_time)
            if self._oldest != stamp:
                self._oldest = stamp
                self._displaced = 0
            if self._displaced + chosen > _CANDIDATES * size:
                best = first
            else:
                self._displaced += chosen

        for entry in held:
            if entry[1] is not best:
                heapq.heappush(heap, entry)
        if best is not first:
            heapq.heappush(heap, (component._device_eviction_key(first), first))
            # The next step considers the *selected* leaf's parent.
            component._evict_device_last_node = best
            if tracer is not None:
                tracer.emit(
                    "decode_leaf_fit",
                    need=need,
                    target=goal,
                    oldest=size,
                    selected=chosen,
                )
        return best.id
