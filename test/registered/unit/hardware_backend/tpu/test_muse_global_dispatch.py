"""Host tests for the global attention layer dispatch and refill boundary."""

import unittest

import jax
import jax.numpy as jnp
import numpy as np

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.megakernels.muse_megakernel.decode.tp.attn import (
    _global_completed_group,
    _global_main_steps,
    _global_refill_bounds_flags,
    _global_refill_page_entries,
    _global_refill_totals,
)

register_tpu_ci(est_time=3, suite="stage-a-test-tpu-unit", chips=1)


class TestGlobalMainSteps(CustomTestCase):
    def test_refill_groups_follow_last_use(self):
        for steps in (1, 4, 6, 11, 12):
            for width in (1, 2, 4, 6):
                groups = [
                    _global_completed_group(i, steps, width) for i in range(steps)
                ]
                self.assertEqual([i for g in groups for i in g], list(range(steps)))
                for t, group in enumerate(groups):
                    if group:
                        self.assertEqual(group.stop, t + 1)
                        self.assertLessEqual(len(group), width)
                        self.assertTrue(len(group) == width or t + 1 == steps)
                # Across ring wrap, suppressed copies must stay suppressed even
                # in later groups with nonzero starting offsets.
                for rem in range(-1, steps + 2):
                    for start in (0, 28, 31):
                        seen = [(start + i) % 32 for g in groups for i in g if i < rem]
                        expected = [
                            (start + i) % 32 for i in range(max(0, min(steps, rem)))
                        ]
                        self.assertEqual(seen, expected)

    def test_dispatch_and_refill_order(self):
        for unroll in (6, 12):

            def run(end, refills, second):
                def dispatch(fn):
                    return jax.lax.cond(second, lambda: fn(17), lambda: fn(3))

                def step(i, acc, *, u_override, inline_ref, refill_rem):
                    self.assertEqual(u_override, unroll)
                    starts, writes = acc
                    pos = i + jnp.arange(unroll)
                    live = jnp.arange(unroll) < refill_rem
                    return (
                        starts.at[i // unroll].add(i + inline_ref),
                        writes.at[pos].add(live.astype(jnp.int32)),
                    )

                return _global_main_steps(
                    dispatch,
                    step,
                    end,
                    unroll,
                    refills,
                    (jnp.zeros(4, jnp.int32), jnp.zeros(4 * unroll, jnp.int32)),
                )

            compiled = jax.jit(run)
            for trips in range(5):
                end = trips * unroll
                for refills in (0, 1, max(0, end - 1), end, end + 1):
                    for second in (False, True):
                        with self.subTest(
                            unroll=unroll, end=end, refills=refills, second=second
                        ):
                            starts, writes = compiled(end, refills, second)
                            expected = np.zeros(4, np.int32)
                            expected[:trips] = np.arange(trips) * unroll + (
                                17 if second else 3
                            )
                            np.testing.assert_array_equal(starts, expected)
                            np.testing.assert_array_equal(
                                writes, np.arange(4 * unroll) < min(end, refills)
                            )

    def test_wide_main_loop_page_reads(self):
        # Even a suppressed DMA reads the corresponding page table entry.
        pages, cp, depth, requests = 4098, 4, 32, 4
        size = pages * requests
        for n_pages, max_pos, expected in (
            (size, 1048576, True),
            (size - 1, 1048576, False),
            (size, 1048577, False),
        ):
            self.assertEqual(
                _global_refill_bounds_flags(
                    pages, n_pages, requests, max_pos, cp, 1024, depth
                )[2],
                expected,
            )

        def entries(v, chunks, base, successor):
            return jnp.stack(
                _global_refill_page_entries(
                    v,
                    chunks,
                    base,
                    successor,
                    successor - chunks * cp,
                    cp,
                    2,
                    pages - 1,
                    pages // cp - 1,
                    size - 1,
                    multi_req=True,
                    direct_refill_ok=True,
                    chunk_clamp_ok=True,
                    need_ent_clamp=False,
                )
            )

        read = jax.jit(jax.vmap(entries, in_axes=(0, None, None, None)))
        for chunks in (15, 31, 32, 33, 43, 44, 45, 147, 1024):
            end = (chunks - 3) // 12 * 12
            virtual = np.arange(end) + depth
            for j, following in ((0, depth), (2, 1), (3, 0)):
                base = j * pages
                nxt = min(j + 1, requests - 1) * pages
                indices = np.asarray(read(virtual, chunks, base, nxt))
                self.assertGreaterEqual(indices.min(), 0)
                self.assertLess(indices.max(), size)
                _, count = _global_refill_totals(
                    chunks, following, depth, multi_req=True, single_kv_ref=False
                )
                active = min(end, int(count))
                wanted = max(0, chunks - depth + following) if chunks >= depth else 0
                self.assertEqual(active, min(end, wanted))
                expected = [
                    (base + v * cp if v < chunks else nxt + (v - chunks) * cp) + i
                    for v in virtual[:active]
                    for i in range(cp)
                ]
                np.testing.assert_array_equal(indices[:active].ravel(), expected)


if __name__ == "__main__":
    unittest.main()
