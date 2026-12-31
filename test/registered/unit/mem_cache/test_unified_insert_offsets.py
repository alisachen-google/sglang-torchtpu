"""Exercise the Python insert walk across raw-token and bigram boundaries."""

import unittest
from array import array
from unittest.mock import patch

import torch
from parameterized import parameterized

from sglang.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kits.unified_radix_cache import fixtures
from sglang.test.kits.unified_radix_cache.config import CacheConfig

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


class TestInsertOffsets(unittest.TestCase):
    def build(self, page, bigram):
        self.page = page
        self.bigram = bigram
        cfg = CacheConfig(page_size=page, is_eagle=bigram)
        with patch.object(fixtures, "get_device", return_value="cpu"):
            self.tree, self.alloc, _ = fixtures.build_fixture(
                cfg, tree_core_backend="python"
            )
        self.tokens = array("q", range(100, 200))
        # Each insert grows the same chain, finishing with a two-page leaf.
        self.chain = self.alloc.alloc(5 * page)
        self.insert(1, self.chain[:page], 0)
        self.insert(3, self.chain[: 3 * page], page)
        self.insert(5, self.chain, 3 * page)

    def key(self, pages, tokens=None, salt="tenant"):
        return RadixKey(
            tokens if tokens is not None else self.tokens,
            extra_key="adapter",
            cache_salt=salt,
            limit=pages * self.page + int(self.bigram),
        )

    def insert(self, pages, slots, kept, tokens=None, rotation=1, output=None):
        return self.tree.insert(
            InsertParams(
                key=self.key(pages, tokens),
                value=slots,
                prev_prefix_len=kept,
                track_adopted_ranges=True,
                rotation_base=rotation,
                output_start=output,
            )
        )

    def check_path(self, key, expected):
        match = self.tree.match_prefix(MatchPrefixParams(key=key))
        torch.testing.assert_close(
            self.tree.path_device_indices(match.last_device_node), expected
        )

    @parameterized.expand([(1, False), (4, False), (1, True), (4, True)])
    def test_split_last_node_and_attach_tail(self, page, bigram):
        self.build(page, bigram)
        fork = self.tokens[:]
        shared = 4 * page
        fork[shared + int(bigram)] = 500
        slots = torch.cat([self.chain[:shared], self.alloc.alloc(2 * page)])
        result = self.insert(6, slots, shared, fork, output=shared + 1)
        self.assertEqual(result.prefix_len, shared)
        self.assertEqual(
            result.adopted_ranges, {ComponentType.FULL: [(shared, 6 * page)]}
        )
        leaf = self.tree.tree_core.node_by_id(result.last_device_node)
        self.assertEqual(leaf.output_offset, 1)
        self.assertEqual(leaf.created_output_offset, 1)
        self.assertEqual(leaf.rotation_base, 1)
        self.assertEqual(len(leaf.key), 2 * page)
        self.assertEqual(
            leaf.key.raw_token_ids(), fork[shared : 6 * page + int(bigram)]
        )
        self.check_path(self.key(5), self.chain)
        self.check_path(self.key(6, fork), slots)
        self.check_path(self.key(6, fork, "other"), slots[:0])
        self.tree.sanity_check()

    @parameterized.expand([(1, False), (4, False), (1, True), (4, True)])
    def test_conflict_with_partial_last_node(self, page, bigram):
        self.build(page, bigram)
        last = self.tree.tree_core.node_by_id(
            self.insert(5, self.chain, 5 * page).last_device_node
        )
        result = self.insert(4, self.chain[: 4 * page], 4 * page, rotation=2)
        self.assertTrue(result.rotation_tail_declined)
        self.assertEqual(result.prefix_len, 4 * page)
        self.assertEqual(result.last_device_node, last.id)
        self.assertEqual(len(last.key), 2 * page)
        self.assertEqual(result.adopted_ranges, {})
        self.check_path(self.key(5), self.chain)
        self.tree.sanity_check()

    @parameterized.expand([(False,), (True,)])
    def test_resume_at_duplicate_free_barriers(self, bigram):
        self.build(4, bigram)
        extra = self.alloc.alloc(24)
        expected = torch.cat([self.chain, extra[20:]])
        core = self.tree.tree_core
        # Treat duplicate frees as barriers to force a resume after each hit.
        with (
            patch.object(core, "_is_deferrable_action", return_value=False),
            patch.object(core, "resume_insert", wraps=core.resume_insert) as resume,
        ):
            result = self.insert(6, extra, 0)
        self.assertGreaterEqual(resume.call_count, 3)
        self.assertEqual(result.prefix_len, 20)
        self.assertEqual(result.adopted_ranges, {ComponentType.FULL: [(20, 24)]})
        self.check_path(self.key(6), expected)
        self.tree.sanity_check()

    @parameterized.expand([(False,), (True,)])
    def test_only_leaf_needs_a_suffix_copy(self, bigram):
        self.build(1, bigram)
        copied = []
        original = RadixKey.__getitem__

        def count(key, index):
            part = original(key, index)
            if isinstance(index, slice) and index.start and index.stop is None:
                copied.append(len(part))
            return part

        slots = torch.cat([self.chain, self.alloc.alloc(1)])
        with patch.object(RadixKey, "__getitem__", count):
            hit = self.insert(5, self.chain, 5)
            self.assertEqual(hit.prefix_len, 5)
            self.assertEqual(copied, [])
            extension = self.insert(6, slots, 5, output=6)
            self.assertEqual(copied, [1])
        leaf = self.tree.tree_core.node_by_id(extension.last_device_node)
        self.assertIsNone(leaf.output_offset)
        self.check_path(self.key(6), slots)
        self.tree.sanity_check()


if __name__ == "__main__":
    unittest.main()
