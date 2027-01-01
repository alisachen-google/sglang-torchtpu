"""Offsets in the Python tree use logical keys, including across insert barriers."""

import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import patch

import torch
from sglang.srt.mem_cache.base_prefix_cache import InsertParams
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_cache.components.full import FullComponent
from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeCore
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.tree_slots import slot_of, tree_slots_of

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

FULL = ComponentType.FULL


def make_tree(page=2, bigram=False):
    params = CacheInitParams(
        disable=False,
        req_to_token_pool=None,
        token_to_kv_pool_allocator=None,
        page_size=page,
        is_eagle=bigram,
        tree_slots=tree_slots_of((FULL,)),
    )
    stub = SimpleNamespace(enable_session_radix_cache=False)
    core = UnifiedTreeCore(
        params, {FULL: FullComponent(stub, params, slot_of(params, FULL))}
    )
    core.is_write_back = True
    return core


def key(tokens, *, bigram=False, limit=None, salt="scope"):
    return RadixKey(
        array("q", tokens),
        extra_key="model",
        is_bigram=bigram,
        limit=limit,
        cache_salt=salt,
    )


def insert(core, k, **kwargs):
    barriers = 0
    step = core.begin_insert(InsertParams(key=k, value=torch.arange(len(k)), **kwargs))
    try:
        while step.result is None:
            barriers += 1
            step = core.resume_insert()
        return step.result, barriers
    finally:
        core.end_insert()


class TestRadixWalkOffsets(unittest.TestCase):
    def test_resume_across_multiple_nodes_then_graft(self):
        for page, bigram in ((1, False), (2, False), (1, True), (2, True)):
            with self.subTest(page=page, bigram=bigram):
                tree = make_tree(page, bigram)
                for n in (2, 4, 6):
                    insert(tree, key(range(n + bigram), bigram=bigram))
                k = key(range(16), bigram=bigram, limit=10 + bigram)
                with patch.object(tree, "_is_deferrable_action", return_value=False):
                    result, barriers = insert(
                        tree, k, output_start=8, track_adopted_ranges=True
                    )
                self.assertGreater(barriers, 0)
                self.assertEqual(result.prefix_len, 6)
                node = tree.node_by_id(result.last_device_node)
                self.assertEqual(node.output_offset, 2)
                self.assertEqual(node.key.cache_salt, k.cache_salt)
                self.assertEqual(node.key.extra_key, k.extra_key)
                self.assertEqual(list(node.key.token_ids), list(range(6, 10 + bigram)))
                self.assertEqual(
                    node.component_data[FULL].value.tolist(), list(range(6, 10))
                )
                k.token_ids[7] = 77
                self.assertEqual(node.key.token_ids[1], 7)
                result, _ = insert(tree, key(range(10 + bigram), bigram=bigram))
                self.assertEqual(result.prefix_len, 10)
                self.assertEqual(result.last_device_node, node.id)

    def test_pin_and_rotation_stop_inside_child(self):
        tree = make_tree()
        for n in (2, 4, 12):
            insert(tree, key(range(n)), rotation_base=1)
        branch = key([*range(7), 99, 100, 101])
        length, node, pinned = tree.match_full_device_prefix(branch)
        self.assertEqual((length, pinned), (6, 12))
        result, _ = insert(tree, branch, rotation_base=0)
        self.assertTrue(result.rotation_tail_declined)
        self.assertEqual((result.prefix_len, result.last_device_node), (6, node))
        spans = [(p, n) for _, p, n in tree._walk_span(branch, len(branch))]
        self.assertEqual(spans, [(0, 2), (2, 2), (4, 2)])
        result, _ = insert(tree, branch, rotation_base=1)
        self.assertEqual(result.prefix_len, 6)
        leaf = tree.node_by_id(result.last_device_node)
        self.assertEqual(list(leaf.key.token_ids), [6, 99, 100, 101])
        self.assertEqual(
            tree.match_full_device_prefix(key(range(8), salt="different"))[0], 0
        )

    def test_host_refill_and_tail_use_their_own_hashes_and_slots(self):
        tree = make_tree()
        for n in (2, 4, 6):
            insert(tree, key(range(n)))
        tree.is_write_back = False
        hashes = [f"page-{i}" for i in range(5)]
        values = torch.arange(20, 30)
        result = tree.insert_host(tree.root_node.id, key(range(10)), values, hashes)
        self.assertEqual(result.prefix_len, 0)
        self.assertEqual(result.total_len, 10)
        values.fill_(-1)
        path = list(tree._walk_span(key(range(10)), 10))
        self.assertEqual(len(path), 4)
        for node, pos, n in path:
            self.assertEqual(node.hash_value, hashes[pos // 2 : (pos + n) // 2])
            self.assertEqual(
                node.component_data[FULL].host_value.tolist(),
                list(range(20 + pos, 20 + pos + n)),
            )
        again = tree.insert_host(tree.root_node.id, key(range(10)), values, hashes)
        self.assertEqual(again.inserted_host_node, result.inserted_host_node)
        self.assertEqual(again.prefix_len, 10)

    def test_fully_matched_walk_never_materializes_a_suffix(self):
        tree = make_tree()
        for n in range(2, 20, 2):
            insert(tree, key(range(n)))
        probe = key(range(18))
        original = RadixKey.__getitem__
        slices = []

        def record(k, item):
            if isinstance(item, slice) and item.start:
                slices.append(item.start)
            return original(k, item)

        with patch.object(RadixKey, "__getitem__", record):
            result, _ = insert(tree, probe)
            self.assertEqual(result.prefix_len, 18)
            self.assertEqual(tree.match_full_device_prefix(probe)[0], 18)
            self.assertEqual(len(list(tree._walk_span(probe, 18))), 9)
            host = tree.insert_host(
                tree.root_node.id, probe, torch.arange(18), [""] * 9
            )
            self.assertEqual(host.prefix_len, 18)
        self.assertEqual(slices, [])


if __name__ == "__main__":
    unittest.main()
