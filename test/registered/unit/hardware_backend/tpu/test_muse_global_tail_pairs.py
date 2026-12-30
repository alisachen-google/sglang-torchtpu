"""Host checks for the rolled global attention next-request page loop."""

import itertools
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.megakernels.muse_megakernel.decode.tp.attn import (
    _global_refill_bounds_flags,
    _global_tn_page_step,
    _use_global_tn_pairs,
)

register_tpu_ci(est_time=3, suite="stage-a-test-tpu-unit", chips=1)


class TestGlobalTailPairs(CustomTestCase):
    def test_compact_loop_selection(self):
        for cp, fp8, direct, flat in itertools.product(
            (1, 2, 3, 4, 8), *(3 * [(False, True)])
        ):
            pair = _use_global_tn_pairs(
                cp, fp8_q=fp8, direct_refill_ok=direct, flat_pg_dst=flat
            )
            if cp not in (2, 4, 8):
                self.assertFalse(pair)
            elif fp8:
                self.assertTrue(pair)
            else:
                self.assertEqual(pair, direct and flat)

    def test_all_offsets_and_wraps_match_single_page_loop(self):
        # A full ring of work covers every shorter positive prefix, including
        # the last chunk before wrap. Page-table stride can include padding.
        for cp, depth in itertools.product((2, 4, 8), (8, 32)):
            stride = depth * cp + 2
            pages = 3 * stride
            need_clamp, _, direct = _global_refill_bounds_flags(
                stride, pages, 3, depth * 1024, cp, 1024, depth
            )
            self.assertTrue(direct)
            self.assertTrue(
                _use_global_tn_pairs(
                    cp, fp8_q=False, direct_refill_ok=direct, flat_pg_dst=True
                )
            )
            first, offset = np.indices((depth, depth * cp // 2), dtype=np.int32)
            first, offset = jnp.asarray(first.ravel()), jnp.asarray(2 * offset.ravel())
            start = 2 * stride

            def issue(slot, idx, pair):
                dest, sem, src = _global_tn_page_step(
                    slot * cp,
                    start,
                    0,
                    start,
                    idx,
                    depth * cp - 1,
                    cp.bit_length() - 1,
                    stride - 1,
                    pages - 1,
                    direct_refill_ok=direct,
                    need_ent_clamp=need_clamp,
                    pair=pair,
                )
                return jnp.stack([jnp.stack([s, d, sem]) for d, s in zip(dest, src)])

            def compare(slot, idx):
                ref = jnp.concatenate([issue(slot, idx + i, False) for i in range(2)])
                return issue(slot, idx, True), ref

            actual, expected = jax.vmap(compare)(first, offset)
            np.testing.assert_array_equal(actual, expected)
            self.assertLess(int(actual[..., 0].max()), pages)
            self.assertLess(int(actual[..., 1].max()), depth * cp)
            self.assertLess(int(actual[..., 2].max()), depth)

    def test_partial_page_table_stays_on_scalar_path(self):
        for stride, entries, maximum in (
            (4098, 4 * 4098 - 1, 1048576),
            (4098, 4 * 4098, 1048577),
            (64, 4 * 64, 16384),
        ):
            _, _, direct = _global_refill_bounds_flags(
                stride, entries, 4, maximum, 4, 1024, 32
            )
            self.assertFalse(direct)
            self.assertFalse(
                _use_global_tn_pairs(
                    4, fp8_q=False, direct_refill_ok=direct, flat_pg_dst=True
                )
            )


if __name__ == "__main__":
    unittest.main()
