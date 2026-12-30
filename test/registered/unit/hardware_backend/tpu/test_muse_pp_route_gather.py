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
            actual = gather_packed_rows(jnp.asarray(x), jnp.asarray(sources))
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

    def test_dispatch_at_serving_shapes(self):
        for count in (4096, 12288, 28672, 61440, 65536, 65664):
            with self.subTest(count=count):
                traced = jax.make_jaxpr(gather_packed_rows)(
                    jax.ShapeDtypeStruct((8192, 1152), jnp.uint32),
                    jax.ShapeDtypeStruct((count,), jnp.int32),
                )
                calls = [e.primitive.name for e in traced.jaxpr.eqns]
                self.assertEqual(calls.count("pallas_call"), int(count <= 65536))


if __name__ == "__main__":
    unittest.main()
