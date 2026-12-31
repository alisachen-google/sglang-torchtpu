# SPDX-License-Identifier: Apache-2.0
"""Address-level parity and upload counts for the block draft verification plan."""

from types import SimpleNamespace
from unittest.mock import patch

import torch
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

from sglang_tpu.experimental.speculative import spec_utils
from sglang_tpu.experimental.speculative.block_info import HostPaddedBlockDraftInput
from sglang_tpu.experimental.speculative.spec_ops import _plan_rows
from sglang_tpu.experimental.speculative.spec_types import TpuSpecVerifyInput
from sglang_tpu.experimental.speculative.spec_utils import BlockVerifyPlanCache

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _packed(bases, starts, capacity):
    return torch.cat(
        [*(x[:, None] + torch.arange(2 * capacity) for x in starts), bases[:, None]],
        dim=1,
    )


class TestBlockPlanCache(CustomTestCase):
    def assert_selected(self, ref, encoded, maps, capacity):
        # Check every preceding commit and both shorter and full steps.
        live = len(ref)
        for delta in range(capacity + 1):
            for width in {1, capacity, max(1, capacity // 2)}:
                lens = torch.zeros(len(encoded), dtype=torch.int64)
                lens[:live] = ref[:, -1] + delta
                for m, actual in enumerate(_plan_rows(encoded, maps, lens, width)):
                    start = 2 * capacity * m + delta
                    expected = torch.zeros((len(encoded), width), dtype=torch.int64)
                    expected[:live] = ref[:, start : start + width]
                    torch.testing.assert_close(actual.cache_locs, expected)
                    torch.testing.assert_close(
                        actual.flat_cache_locs, expected.flatten()
                    )
                    torch.testing.assert_close(actual.first_cache_locs, expected[:, 0])
                    torch.testing.assert_close(
                        actual.positions, lens[:, None] + torch.arange(width)
                    )

    def test_reuse_with_positive_and_negative_offsets(self):
        # Two rows advance by different amounts. One physical base is
        # below the logical length and the other is above it.
        for maps in (1, 2):
            for capacity in (1, 4, 8, 16):
                cache = BlockVerifyPlanCache()
                bases = torch.tensor([0, 1_500_000])
                physical = [torch.tensor([10000, 1024]), torch.tensor([300, 10240])][
                    :maps
                ]
                step = torch.tensor([1, capacity])
                a = _packed(bases, physical, capacity)
                b = _packed(bases + step, [x + step for x in physical], capacity)
                before = a.clone()
                with patch.object(
                    spec_utils, "padded_h2d", wraps=spec_utils.padded_h2d
                ) as upload:
                    first = cache.upload(a, maps, 4, "cpu")
                    second = cache.upload(b, maps, 4, "cpu")
                    self.assertIs(first, second)
                    self.assertEqual(upload.call_count, 1)
                torch.testing.assert_close(a, before)
                self.assert_selected(a, first, maps, capacity)
                self.assert_selected(b, second, maps, capacity)

    def test_nonconsecutive_and_replaced_maps(self):
        cache = BlockVerifyPlanCache()
        bases = torch.tensor([40, 70])
        first = _packed(bases, [bases + 256, bases + 16], 4)
        old = cache.upload(first, 2, 2, "cpu")
        for column in (0, 4, 7, 8, 10, 15):
            x = first.clone()
            x[1, column] += 500
            got = cache.upload(x, 2, 2, "cpu")
            self.assertIsNot(got, old)
            torch.testing.assert_close(got, x)
            self.assert_selected(x, got, 2, 4)
        for start in (0, 8):
            x = first.clone()
            x[0, start : start + 8] += 4096
            got = cache.upload(x, 2, 2, "cpu")
            self.assertIsNot(got, old)
            self.assert_selected(x, got, 2, 4)
        self.assert_selected(first, old, 2, 4)

    def test_key_covers_every_row_map_and_bucket(self):
        x = _packed(torch.tensor([30, 40]), [torch.tensor([300, 400])], 4)
        cache = BlockVerifyPlanCache()
        old = cache.upload(x, 1, 2, "cpu")
        for a, maps, pad in ((x, 2, 2), (x, 2, 4), (x[:1], 2, 4), (x.flip(0), 2, 4)):
            got = cache.upload(a, maps, pad, "cpu")
            self.assertIsNot(got, old)
            self.assert_selected(a, got, maps, 4 // maps)
            old = got

    def test_from_batch_keeps_absolute_host_rows_and_chain_plan(self):
        base = torch.tensor([10, 12])
        idx = torch.tensor([1, 2])
        slots = base[:, None] + torch.arange(8) + 80
        info = HostPaddedBlockDraftInput(bonus_tokens=idx, new_seq_lens=base)
        info.tpu_verify_cache_candidates = slots
        info.tpu_committed_lens = base
        info.tpu_req_pool_indices = idx
        info.tpu_verify_window_rows = 4
        batch = SimpleNamespace(
            spec_info=info,
            req_pool_indices=idx,
            req_pool_indices_cpu=idx,
            seq_lens_cpu=base,
            device="cpu",
        )
        swa = torch.arange(256) + 7
        before = slots.clone()
        cache = BlockVerifyPlanCache()
        expected = torch.cat((slots, swa[slots], base[:, None]), dim=1)
        plain = TpuSpecVerifyInput.from_batch(batch, 4, 2, swa_slot_map=swa)
        torch.testing.assert_close(plain.verify_plan, expected)
        first = TpuSpecVerifyInput.from_batch(
            batch, 4, 2, swa_slot_map=swa, block_plan_cache=cache
        )
        second = TpuSpecVerifyInput.from_batch(
            batch, 4, 2, extra_candidates=swa[slots], block_plan_cache=cache
        )
        self.assertIs(first.verify_plan, second.verify_plan)
        self.assert_selected(expected, first.verify_plan, 2, 4)
        torch.testing.assert_close(slots, before)
        self.assertIs(first.verify_cache_candidates_cpu, slots)
        self.assertEqual(first.verify_plan_maps, 2)
