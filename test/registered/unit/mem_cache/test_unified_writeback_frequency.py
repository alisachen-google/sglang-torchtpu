"""Frequency keys of FULL leaves in a write-back Python tree."""

import unittest
from array import array
from itertools import count
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.mem_cache.allocator import TokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import InsertParams
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.tree_slots import tree_slots_of

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def make_cache(policy):
    allocator = MagicMock(spec=TokenToKVPoolAllocator)
    allocator.device = torch.device("cpu")
    allocator.page_size = 1
    slots = count(1)
    allocator.alloc.side_effect = lambda n: torch.tensor(
        [next(slots) for _ in range(n)], dtype=torch.int64
    )
    cache = UnifiedRadixCache(
        CacheInitParams(
            disable=False,
            req_to_token_pool=MagicMock(spec=ReqToTokenPool),
            token_to_kv_pool_allocator=allocator,
            page_size=1,
            tree_slots=tree_slots_of((ComponentType.FULL,)),
            tree_core_backend="python",
            eviction_policy=policy,
        )
    )
    cache.tree_core.is_write_back = True
    return cache


def insert(cache, tokens, *, inserted=0):
    result = cache.insert(
        InsertParams(
            key=RadixKey(array("q", tokens)),
            value=cache.token_to_kv_pool_allocator.alloc(len(tokens)),
            inserted_len=inserted,
        )
    )
    return cache.tree_core.node_by_id(result.last_device_node)


class TestWriteBackFrequency(unittest.TestCase):
    def test_older_reused_leaf_outlives_new_one(self):
        for policy in ("lfu", "slru"):
            with self.subTest(policy=policy):
                cache = make_cache(policy)
                tree = cache.tree_core
                tree.enable_hicache = True
                tree.write_through_threshold = 1
                with patch.object(tree, "_insert_backup_action") as backup:
                    hot = insert(cache, [1, 2])
                    self.assertIs(hot, insert(cache, [1, 2]))
                    cold = insert(cache, [3, 4])
                    backup.assert_not_called()
                self.assertEqual((hot.hit_count, cold.hit_count), (2, 1))
                self.assertLess(hot.last_access_time, cold.last_access_time)
                # Stop at selection, before the controller starts a transfer.
                full = ComponentType.FULL
                tree.evict_device_start(full, 2)
                try:
                    victim = tree.evict_device_next_node(full, {})
                    self.assertEqual(victim.node_id, cold.id)
                finally:
                    tree.evict_device_end(full)

    def test_already_counted_chunk_is_not_a_new_hit(self):
        cache = make_cache("lfu")
        head = insert(cache, [1, 2])
        leaf = insert(cache, [1, 2, 3, 4], inserted=2)
        self.assertEqual((head.hit_count, leaf.hit_count), (1, 1))
        insert(cache, [1, 2, 3, 4], inserted=4)
        self.assertEqual((head.hit_count, leaf.hit_count), (1, 1))
        insert(cache, [1, 2, 3, 4])
        self.assertEqual((head.hit_count, leaf.hit_count), (2, 2))

    def test_split_preserves_prior_hits(self):
        cache = make_cache("SLRU")
        first = insert(cache, [1, 2, 3, 4])
        second = insert(cache, [1, 2, 5, 6])
        self.assertIs(first.parent, second.parent)
        self.assertEqual(
            (first.parent.hit_count, first.hit_count, second.hit_count), (2, 1, 1)
        )

    def test_default_skips_frequency_tracking(self):
        cache = make_cache("lru")
        first = insert(cache, [1, 2])
        insert(cache, [1, 2])
        self.assertEqual(first.hit_count, 0)

    def test_non_write_back_still_counts_visits(self):
        cache = make_cache("lru")
        cache.tree_core.is_write_back = False
        first = insert(cache, [1, 2])
        insert(cache, [1, 2])
        self.assertEqual(first.hit_count, 2)


if __name__ == "__main__":
    unittest.main()
