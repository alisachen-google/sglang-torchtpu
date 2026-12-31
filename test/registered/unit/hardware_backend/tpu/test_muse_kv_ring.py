# SPDX-License-Identifier: Apache-2.0
"""Host tests for whole-page SAL transfers and K/V reads."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang.test.ci.ci_register import register_tpu_ci
from sglang_tpu.megakernels.muse_megakernel.common.consts import LANE
from sglang_tpu.megakernels.muse_megakernel.decode.tp import kv_ring

register_tpu_ci(est_time=10, suite="stage-a-test-tpu-unit", chips=1)


@pytest.mark.parametrize("ps", [LANE, 2 * LANE, 4 * LANE])
@pytest.mark.parametrize("dtype", [jnp.float8_e4m3fn, jnp.bfloat16])
@pytest.mark.parametrize("mode", ["global", "flat_swa", "second_half", "flat_pages"])
def test_page_order_and_head_bits(ps, dtype, mode):
    """Use nonconsecutive and repeated pages. Check both halves of every head."""
    heads, dim = 2, 64
    pack = 32 // jnp.finfo(dtype).bits
    rows = dim // pack
    words = 2 * heads * rows
    page = (2 * heads, rows, pack, ps)
    cp = 4 if mode in ("global", "flat_pages") else 2
    order = [6, 1, 6, 2][:cp]
    first = 4 - cp
    start = LANE if ps > LANE else 0
    span = cp * ps - start
    shape = (2, 4, *page)
    rng = np.random.default_rng(961)
    pool = jnp.asarray(rng.uniform(-128, 128, size=(7, *page)), dtype=dtype)

    def kernel(src, out, ring, sems):
        slot = 3 if mode == "flat_swa" else 1
        sem = sems.at[slot]
        for j, physical in enumerate(order):
            if mode == "flat_pages":
                dest = ring.reshape(8, *page).at[4 + j]
            elif mode == "flat_swa":
                dest = ring.reshape(4, 2, *page).at[slot, j]
            else:
                dest = ring.at[1, first + j]
            kv_ring.start_kv_page(src, jnp.int32(physical), dest, sem)
        w = (
            kv_ring.page_words(ring, 8 // cp, cp, words, ps)
            if mode == "flat_swa"
            else kv_ring.page_words(ring, 2, 4, words, ps)
        )
        cursor = 0 if mode == "flat_swa" else first
        block = w.at[slot, pl.ds(cursor, cp)]
        pltpu.make_async_copy(block, block, sem).wait()
        for i in range(2):
            x = kv_ring.load_heads(
                w, slot, cursor * ps + start, span, heads, rows, dtype, value=bool(i)
            )
            out[i, :, :] = x.astype(jnp.float32)
        shifted = kv_ring.load_words(
            w, slot, 0, rows, jnp.int32(start), span, first_page=cursor
        )
        out[2, :dim, :] = pltpu.bitcast(shifted, dtype).astype(jnp.float32)
        out[2, dim:, :] = jnp.zeros((dim, span), jnp.float32)

    call = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((3, heads * dim, span), jnp.float32),
        in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
        scratch_shapes=(pltpu.VMEM(shape, dtype), pltpu.SemaphoreType.DMA((4,))),
        interpret=True,
    )
    got = np.asarray(call(pool))
    expected = (
        np.asarray(pool, dtype=np.float32)[order]
        .reshape(cp, heads, 2, dim, ps)
        .transpose(2, 1, 3, 0, 4)
        .reshape(2, heads * dim, cp * ps)
    )[:, :, start:]
    np.testing.assert_array_equal(got[:2].view(np.uint32), expected.view(np.uint32))
    np.testing.assert_array_equal(
        got[2, :dim].view(np.uint32), expected[0, :dim].view(np.uint32)
    )


@pytest.mark.parametrize(
    "order",
    [
        (0, 1, 2, 3),
        (5, 6, 7, 8),
        (2, 1, 4, 5),
        (2, 3, 3, 5),
        (2, 3, 4, 0),
        (8, 0, 1, 2),
        (0, 0, 0, 0),
        (3, 4),
        (8, 3),
    ],
)
def test_chunk_dma_order(order):
    """The same wait covers a physical run or a gather, including padding."""
    page = (4, 16, 4, 256)
    count = len(order)
    dtype = jnp.float8_e4m3fn
    pool = jnp.asarray(
        np.random.default_rng(77).uniform(-8, 8, size=(9, *page)), dtype=dtype
    )

    def kernel(src, ids, out, ring, sems):
        pages = [ids[i] for i in range(count)]
        slot = jnp.int32(1)
        sem = sems.at[slot]
        kv_ring.start_kv_chunk(src, pages, ring, slot, sem)
        block = ring.at[slot]
        pltpu.make_async_copy(block, block, sem).wait()
        out[...] = ring[slot]

    call = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((count, *page), dtype),
        in_specs=[pl.BlockSpec(memory_space=pltpu.HBM), pl.BlockSpec()],
        scratch_shapes=(
            pltpu.VMEM((2, count, *page), dtype),
            pltpu.SemaphoreType.DMA((2,)),
        ),
        interpret=True,
    )
    got = np.asarray(call(pool, jnp.array(order, dtype=jnp.int32)))
    expected = np.asarray(pool)[list(order)]
    np.testing.assert_array_equal(got.view(np.uint8), expected.view(np.uint8))
