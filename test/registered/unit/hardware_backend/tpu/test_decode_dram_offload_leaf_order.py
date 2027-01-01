"""CPU coverage of FULL pressure on a decode behind a pipeline prefill."""

from array import array
from types import SimpleNamespace
from unittest.mock import Mock

from sglang.srt.mem_cache.base_prefix_cache import EvictParams, MatchPrefixParams
from sglang.srt.mem_cache.evict_policy import LFUStrategy
from sglang.srt.mem_cache.kv.alloc.demand import KVDemand
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.components.full import FullComponent
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.disaggregation.decode_dram_offload import dram_offload_hooks as hooks
from sglang_tpu.testing.decode_dram_offload import (
    device_hit,
    full_cache,
    insert_tokens,
    root_node,
)

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class TestDeviceLeaves(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.cache, self.allocator = full_cache(kv_size=128)
        self.trace = Mock()
        self.extension = hooks.DecodeDramOffloadExtension(
            landing=SimpleNamespace(tracer=self.trace),
            source=None,
            serves_from_chips=True,
        )
        self.cache.cache_controller.decode_dram_extension = self.extension
        self.tree = self.cache.tree_core
        for owner, name, wrapper in (
            (UnifiedRadixCache, "evict_pool_shortfalls", hooks._decode_pool_shortfalls),
            (FullComponent, "_evict_device_next_node", hooks._decode_next_leaf),
            (UnifiedRadixCache, "_evict_device_leaf", hooks._evict_device_leaf),
        ):
            original = getattr(owner, name)
            self.addCleanup(setattr, owner, name, original)
            hooks._wrap(owner, name, wrapper)

    def fill(self, *lengths):
        self.keys = [[i + 1] * n for i, n in enumerate(lengths)]
        for key in self.keys:
            insert_tokens(self.cache, self.allocator, key)

    def evict(self, count):
        before = self.allocator.available_size()
        result = self.cache.evict(EvictParams(num_tokens=count))
        freed = self.allocator.available_size() - before
        self.assertEqual(freed, result.num_tokens_evicted)
        self.assertFalse(self.cache.ongoing_write_through)
        return freed

    def hits(self):
        return [device_hit(self.cache, key) for key in self.keys]

    def test_tiny_demand_on_a_sparse_tree(self):
        self.fill(80, 1, 8)
        self.assertEqual(self.evict(1), 8)
        self.assertEqual(self.hits(), [80, 1, 0])
        self.trace.emit.assert_called_once_with(
            "decode_leaf_fit", need=1, target=7, oldest=80, selected=8
        )

    def test_many_small_leaves_keep_an_exact_match(self):
        self.fill(80, 1, 8, *([1] * 20))
        self.assertEqual(self.evict(1), 1)
        self.assertEqual(self.hits()[:3], [80, 0, 8])

    def test_the_target_cannot_extend_the_walk(self):
        self.fill(4, 1, 80)
        self.assertEqual(self.evict(1), 4)
        self.assertEqual(self.hits(), [0, 1, 80])
        self.trace.emit.assert_not_called()

    def test_respect_a_larger_allocation_shortfall(self):
        self.fill(80, 1, 8, 11)
        goal = self.allocator.available_size() + 10
        self.cache.evict_pool_shortfalls(KVDemand(full_tokens=goal))
        self.assertEqual(self.hits(), [80, 1, 8, 0])
        self.assertEqual(self.allocator.available_size(), goal + 1)

    def test_never_budget_locked_memory(self):
        self.fill(80, 24, 1, 8)
        k = RadixKey(array("q", self.keys[0]))
        hit = self.cache.match_prefix(MatchPrefixParams(key=k))
        lock = self.cache.lock(hit.last_device_node)
        try:
            self.assertEqual(self.evict(1), 1)
            self.assertEqual(self.hits(), [80, 24, 0, 8])
        finally:
            self.cache.unlock(lock)

    def test_only_the_remaining_demand_matters(self):
        self.fill(4, 20, 10, 6)
        self.assertEqual(self.evict(14), 14)
        self.assertEqual(self.hits(), [0, 20, 0, 6])
        self.trace.emit.assert_called_once_with(
            "decode_leaf_fit", need=10, target=10, oldest=20, selected=10
        )

    def test_allocate_by_shortfall_instead_of_the_whole_walk_quota(self):
        self.fill(24, 4, 8)
        free = self.allocator.available_size()
        result = self.cache.evict_pool_shortfalls(KVDemand(full_tokens=free + 4))
        self.assertEqual(result.num_tokens_evicted, 4)
        self.assertEqual(self.allocator.available_size(), free + 4)
        self.trace.emit.assert_called_once_with(
            "decode_leaf_fit", need=4, target=4, oldest=24, selected=4
        )
        self.assertEqual(self.hits(), [24, 0, 8])
        self.assertIsNone(self.extension.leaf_order.target)

    def test_actual_allocator_progress_counts_after_the_first_victim(self):
        self.fill(4, 24, 6)
        free = self.allocator.available_size()
        result = self.cache.evict_pool_shortfalls(KVDemand(full_tokens=free + 10))
        self.assertEqual(result.num_tokens_evicted, 10)
        self.assertEqual(self.hits(), [0, 24, 0])

    def test_failed_allocations_do_not_leak_their_target(self):
        order = self.extension.leaf_order

        def fail(cache, demand):
            self.assertEqual(order.target, demand.full_tokens)
            raise RuntimeError("aborted")

        with self.assertRaisesRegex(RuntimeError, "aborted"):
            hooks._decode_pool_shortfalls(fail, self.cache, KVDemand(full_tokens=7))
        self.assertIsNone(order.target)

    def test_stay_at_the_cold_end(self):
        self.fill(30, 24, 20, 16, 8)
        self.assertEqual(self.evict(8), 16)
        self.assertEqual(self.hits(), [30, 24, 20, 0, 8])

    def test_keep_lru_on_an_equal_distance(self):
        self.fill(12, 4)
        self.assertEqual(self.evict(8), 12)
        self.assertEqual(self.hits(), [0, 4])
        self.trace.emit.assert_not_called()

    def test_revisit_the_parent_of_the_actual_victim(self):
        self.fill(24, 8)
        # Matching part of the second key splits it into a chain, 4 + 4.
        self.assertEqual(device_hit(self.cache, self.keys[1][:4]), 4)
        self.assertTrue(root_node(self.cache, 2).children)
        self.assertEqual(self.evict(8), 8)
        self.assertEqual(self.hits(), [24, 0])

    def test_reinsert_the_skipped_leaf_before_asking_for_more(self):
        self.fill(20, 4)
        self.assertEqual(self.evict(8), 24)
        self.assertEqual(self.hits(), [0, 0])

    def test_leave_locked_pages_intact(self):
        self.fill(24, 4, 8)
        key = RadixKey(array("q", self.keys[1]))
        hit = self.cache.match_prefix(MatchPrefixParams(key=key))
        lock = self.cache.lock(hit.last_device_node)
        try:
            self.assertEqual(self.evict(4), 8)
            self.assertEqual(self.hits(), [24, 4, 0])
        finally:
            self.cache.unlock(lock)
        self.assertEqual(self.evict(128), 28)
        self.assertEqual(self.allocator.available_size(), 128)

    def test_skip_queued_victims(self):
        self.fill(24, 4, 8)
        queued = root_node(self.cache, 2)
        queued.write_back_queued = True
        try:
            self.assertEqual(self.evict(4), 8)
        finally:
            queued.write_back_queued = False
        self.assertEqual(self.hits(), [24, 4, 0])

    def test_the_oldest_cannot_keep_displacing_small_new_leaves(self):
        self.fill(4, *([2] * 10))
        for _ in range(8):
            self.assertEqual(self.evict(2), 2)
        self.assertEqual(self.evict(2), 4)
        self.assertEqual(self.hits(), [0] * 9 + [2, 2])

    def test_honor_frequency_order(self):
        self.fill(24, 4)
        self.tree.eviction_strategy = LFUStrategy()
        self.assertEqual(self.evict(4), 24)
        self.trace.emit.assert_not_called()

    def test_honor_session_order(self):
        self.fill(24, 4)
        self.tree.enable_session_radix_cache = True
        self.assertEqual(self.evict(4), 24)
        self.trace.emit.assert_not_called()

    def test_no_reordering_on_prefill_or_host_serving_decode(self):
        component = SimpleNamespace(cache=self.cache, tree_core=self.tree)
        for extension in (
            None,
            hooks.PrefillDramOffloadExtension(recall=None, push=None),
            hooks.DecodeDramOffloadExtension(landing=None, source=None),
        ):
            self.cache.cache_controller.decode_dram_extension = extension
            upstream = Mock(return_value=17)
            self.assertEqual(hooks._decode_next_leaf(upstream, component, {}), 17)
            upstream.assert_called_once_with(component, {})

    def test_hooks_are_installed_together(self):
        self.assertIn(
            (UnifiedRadixCache, "evict_pool_shortfalls", hooks._decode_pool_shortfalls),
            hooks._patch_targets(),
        )
        self.assertIn(
            (FullComponent, "_evict_device_next_node", hooks._decode_next_leaf),
            hooks._patch_targets(),
        )
