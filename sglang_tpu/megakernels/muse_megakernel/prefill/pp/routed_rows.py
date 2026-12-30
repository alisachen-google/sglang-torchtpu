# SPDX-License-Identifier: Apache-2.0
"""DMA gather for the expert-sorted packed rows of a PP stage."""

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def gather_packed_rows(packed: jax.Array, indices: jax.Array) -> jax.Array:
    """Gather unsigned packed activations in router order.

    The router supplies valid, possibly repeated source rows. Each output row
    is copied once. Use the regular gather for short or unaligned segments and
    for shapes beyond the scalar and vector scratch budgets.
    """
    rows, width = packed.shape
    (count,) = indices.shape
    tile = 256
    # Restrict DMA to the large tail of expert dispatch. In particular,
    # the first segment and the entire smaller buckets stay on the array
    # gather. Keep the route table between 128 and 256 KiB in scalar memory.
    if (
        packed.dtype != jnp.uint32
        or indices.dtype != jnp.int32
        or width % 128
        or not width
        or rows < tile
        or count % tile
        or not 128 * 1024 <= indices.nbytes <= 256 * 1024
        or 3 * tile * width * packed.dtype.itemsize > 4 * 1024 * 1024
    ):
        return packed[indices]
    return _gather_dma(packed, indices, tile=tile, unroll=16)


def _gather_dma(packed, indices, *, tile, unroll):
    """Stage three tiles so HBM reads can overlap the preceding block write."""
    count = indices.size
    rows, width = packed.shape
    slots = 3
    blocks = count // tile
    assert rows >= tile and indices.dtype == jnp.int32
    assert blocks >= slots and count % tile == tile % unroll == 0

    def kernel(ids, x, y, buf, reads, writes):
        def read(i):
            slot = i % slots

            def group(g, _):
                for offset in range(unroll):
                    row = g * unroll + offset
                    # Unlike array indexing a DMA cannot clip out-of-range
                    # addresses. Normalize negative indices and clamp at the
                    # address calculation, including during scratch launches.
                    idx = ids[i * tile + row]
                    idx = jnp.where(idx < 0, idx + rows, idx)
                    src = jnp.clip(idx, 0, rows - 1)
                    pltpu.make_async_copy(
                        x.at[pl.ds(src, 1)],
                        buf.at[slot, pl.ds(row, 1)],
                        reads.at[slot],
                    ).start()
                return ()

            lax.fori_loop(0, tile // unroll, group, ())

        def write_dma(i):
            slot = i % slots
            return pltpu.make_async_copy(
                buf.at[slot], y.at[pl.ds(i * tile, tile)], writes.at[slot]
            )

        def write(i):
            # One wait consumes the bytes of all row reads for this slot.
            # The contiguous source slice only describes the transfer size.
            slot = i % slots
            pltpu.make_async_copy(
                x.at[pl.ds(0, tile)], buf.at[slot], reads.at[slot]
            ).wait()
            write_dma(i).start()

        read(0)
        for i in range(1, slots):
            read(i)
            write(i - 1)

        def rotate(i, _):
            write_dma(i - slots).wait()
            read(i)
            write(i - 1)
            return ()

        lax.fori_loop(slots, blocks, rotate, ())
        write(blocks - 1)
        for i in range(blocks - slots, blocks):
            write_dma(i).wait()

    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((count, width), packed.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
            out_specs=pl.BlockSpec(memory_space=pl.ANY),
            scratch_shapes=[
                pltpu.VMEM((slots, tile, width), packed.dtype),
                pltpu.SemaphoreType.DMA((slots,)),
                pltpu.SemaphoreType.DMA((slots,)),
            ],
        ),
        name="pp_gather_packed_rows",
    )(indices, packed)
