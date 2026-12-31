"""Checkpoint slot ownership with a CPU request table."""

import unittest
from unittest.mock import patch

import torch

from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kits.unified_radix_cache import fixtures
from sglang.test.kits.unified_radix_cache.config import CacheConfig
from sglang.test.kits.unified_radix_cache.mixins import UnifiedRadixCacheFixtures

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


class TestCheckpointSlots(UnifiedRadixCacheFixtures, unittest.TestCase):
    cfg = CacheConfig(
        components=(ComponentType.FULL, ComponentType.SWA),
        page_size=4,
        sliding_window_size=8,
        kv_size=128,
        max_context_len=64,
    )

    def setUp(self):
        with patch.object(fixtures, "get_device", return_value="cpu"):
            self.tree, self.alloc, self.pool = fixtures.build_fixture(
                self.cfg, tree_core_backend="python"
            )

    def request(self, pages):
        return self._make_inflight_req(
            self.tree, self.alloc, self.pool, self._make_seq(1, pages)
        )

    def check_row(self, req, expected):
        length = len(expected)
        self.assertEqual(req.kv.cache_protected_len, length)
        row = self.pool.req_to_token[req.kv.req_pool_idx, :length]
        torch.testing.assert_close(row, expected, check_dtype=False)
        canonical = self.tree.path_device_indices(req.last_node)
        torch.testing.assert_close(row, canonical, check_dtype=False)

    def test_new_path_then_append_and_repeat(self):
        req, slots = self.request(5)
        with (
            patch.object(
                self.tree, "path_device_indices", wraps=self.tree.path_device_indices
            ) as path,
            patch.object(self.pool, "write", wraps=self.pool.write) as write,
        ):
            self.tree.checkpoint(req, up_to=3 * self.cfg.page_size)
            self.tree.checkpoint(req, up_to=req.extend_end)
            self.tree.checkpoint(req, up_to=req.extend_end)
        path.assert_not_called()
        write.assert_not_called()
        self.check_row(req, slots)
        self.tree.unlock(req.lock)
        self.tree.sanity_check()

    def test_racing_prompt_and_fresh_tail(self):
        # The second row was allocated before the first reached the tree.
        winner, first = self.request(3)
        second, extra = self.request(5)
        self.tree.checkpoint(winner, up_to=winner.extend_end)
        self.assertFalse(torch.equal(first, extra[: len(first)]))
        with patch.object(self.pool, "write", wraps=self.pool.write) as write:
            self.tree.checkpoint(second, up_to=second.extend_end)
        write.assert_called_once()
        self.check_row(winner, first)
        self.check_row(second, torch.cat([first, extra[len(first) :]]))
        self.tree.unlock(second.lock)
        self.tree.unlock(winner.lock)
        self.tree.sanity_check()

    def test_missing_receipt_keeps_rebind(self):
        req, slots = self.request(3)
        insert = self.tree.insert

        def untracked(params):
            params.track_adopted_ranges = False
            result = insert(params)
            self.assertIsNone(result.adopted_ranges)
            return result

        with (
            patch.object(self.tree, "insert", side_effect=untracked),
            patch.object(self.pool, "write", wraps=self.pool.write) as write,
        ):
            self.tree.checkpoint(req, up_to=req.extend_end)
        write.assert_called_once()
        self.check_row(req, slots)
        self.tree.unlock(req.lock)
        self.tree.sanity_check()

    def test_window_receipt_cannot_replace_full_receipt(self):
        req, slots = self.request(3)
        insert = self.tree.insert

        def window_only(params):
            result = insert(params)
            result.adopted_ranges = {ComponentType.SWA: [(0, len(slots))]}
            return result

        with (
            patch.object(self.tree, "insert", side_effect=window_only),
            patch.object(self.pool, "write", wraps=self.pool.write) as write,
        ):
            self.tree.checkpoint(req, up_to=req.extend_end)
        write.assert_called_once()
        self.check_row(req, slots)
        self.tree.unlock(req.lock)
        self.tree.sanity_check()


if __name__ == "__main__":
    unittest.main()
