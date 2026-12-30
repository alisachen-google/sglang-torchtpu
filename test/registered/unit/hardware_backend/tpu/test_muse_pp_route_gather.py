# SPDX-License-Identifier: Apache-2.0
"""Host checks for expert dispatch, including waits and slot reuse."""

import unittest

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental.pallas import tpu as pltpu

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.megakernels.muse_megakernel.prefill.pp.routed_rows import (
    _gather_dma,
    gather_packed_rows,
)

register_tpu_ci(est_time=15, suite="stage-a-test-tpu-unit", chips=1)


class TestMusePPRouteGather(CustomTestCase):
    def test_ring_and_duplicate_sources(self):
        rng = np.random.default_rng(59)
        x = rng.integers(0, 2**32, size=(16, 128), dtype=np.uint32)
        for mode in ("eager", "on_wait"):
            with pltpu.force_tpu_interpret_mode(
                pltpu.InterpretParams(detect_races=True, dma_execution_mode=mode)
            ):
                # Include fill and drain only, one reuse, and multiple wraps.
                for blocks in (3, 4, 5, 9):
                    with self.subTest(mode=mode, blocks=blocks):
                        idx = rng.integers(0, len(x), size=blocks * 8, dtype=np.int32)
                        idx[[0, 7, 8, -1]] = [0, 15, 15, 0]
                        actual = _gather_dma(
                            jnp.asarray(x), jnp.asarray(idx), tile=8, unroll=4
                        )
                        np.testing.assert_array_equal(actual, x[idx])

    def test_dma_address_bounds(self):
        x = jnp.arange(16 * 128, dtype=jnp.uint32).reshape(16, 128)
        values = (0, -1, -16, -17, 15, 16, 17, -(2**31), 2**31 - 1)
        src = jnp.asarray((values * 5)[:40], dtype=jnp.int32)
        expected = x[src]
        with pltpu.force_tpu_interpret_mode(
            pltpu.InterpretParams(detect_races=True, dma_execution_mode="on_wait")
        ):
            actual = _gather_dma(x, src, tile=8, unroll=4)
        np.testing.assert_array_equal(actual, expected)

    def test_routing_order(self):
        # Include the scale words and arbitrary bit patterns in the check.
        rng = np.random.default_rng(97)
        x = rng.integers(0, 2**32, size=(128, 1152), dtype=np.uint32)
        experts = rng.integers(0, 32, size=(128, 4), dtype=np.int32)
        order = np.argsort(experts.ravel(), kind="stable")
        sources = (order // experts.shape[1]).astype(np.int32)
        with pltpu.force_tpu_interpret_mode(
            pltpu.InterpretParams(detect_races=True, dma_execution_mode="on_wait")
        ):
            actual = _gather_dma(
                jnp.asarray(x), jnp.asarray(sources), tile=128, unroll=16
            )
            np.testing.assert_array_equal(actual, x[sources])

    def test_reference_for_ineligible_segments(self):
        for rows, width, count, dtype in (
            (256, 128, 0, jnp.uint32),
            (256, 128, 256, jnp.uint32),
            (256, 128, 521, jnp.uint32),
            (256, 132, 512, jnp.uint32),
            (64, 128, 512, jnp.uint32),
            (256, 128, 512, jnp.float32),
        ):
            with self.subTest(rows=rows, width=width, count=count, dtype=dtype):
                x = jnp.arange(rows * width, dtype=dtype).reshape(rows, width)
                src = jnp.arange(count, dtype=jnp.int32) % rows
                np.testing.assert_array_equal(gather_packed_rows(x, src), x[src])

    def test_smaller_prefill_keeps_both_original_gathers(self):
        for rows in (1024, 2048, 4096):
            for count in (4096, rows * 8 - 4096):
                with self.subTest(rows=rows, count=count):
                    traced = jax.make_jaxpr(gather_packed_rows)(
                        jax.ShapeDtypeStruct((rows, 1152), jnp.uint32),
                        jax.ShapeDtypeStruct((count,), jnp.int32),
                    )
                    self.assertNotIn(
                        "pallas_call", [e.primitive.name for e in traced.jaxpr.eqns]
                    )

    def test_dispatch_at_serving_shapes(self):
        for count in (4096, 12288, 28672, 32768, 32896, 61440, 65536, 65664):
            with self.subTest(count=count):
                traced = jax.make_jaxpr(gather_packed_rows)(
                    jax.ShapeDtypeStruct((8192, 1152), jnp.uint32),
                    jax.ShapeDtypeStruct((count,), jnp.int32),
                )
                calls = [e.primitive.name for e in traced.jaxpr.eqns]
                self.assertEqual(
                    calls.count("pallas_call"),
                    int(32768 <= count <= 65536 and count % 256 == 0),
                )


if __name__ == "__main__":
    unittest.main()
