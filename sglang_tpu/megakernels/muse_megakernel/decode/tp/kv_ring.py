# SPDX-License-Identifier: Apache-2.0
"""Page-shaped SEQ_ALONG_LANE scratch for the dedicated TP attention ring."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.megakernels.muse_megakernel.common.consts import LANE


def start_kv_page(pool, page, destination, sem):
    """Keep the pool's entire page layout, including the packed head axis."""
    assert pool.shape[1:] == destination.shape
    pltpu.make_async_copy(pool.at[page], destination, sem).start()


def start_kv_chunk(pool, pages, ring, slot, sem):
    """Copy a full ring slot, coalescing only consecutive physical pages.

    A logical chunk may cross a prefix boundary or repeat a padding page.
    Check every index before issuing a range DMA. Both arms signal the
    same byte count to the existing per-slot wait.
    """
    count = len(pages)
    assert count > 1 and ring.shape[1:] == (count, *pool.shape[1:])
    first = pages[0]
    consecutive = pages[1] == first + 1
    for i in range(2, count):
        consecutive &= pages[i] == first + i

    def together():
        pltpu.make_async_copy(pool.at[pl.ds(first, count)], ring.at[slot], sem).start()

    def separate():
        for i, page in enumerate(pages):
            start_kv_page(pool, page, ring.at[slot, i], sem)

    jax.lax.cond(consecutive, together, separate)


def page_words(ring, slots, pages, words, page_size):
    """One physical page per ring position, with all tokens on the last axis."""
    return ring.bitcast(jnp.uint32).reshape(slots, pages, words, page_size)


def load_words(ring, slot, off, rows, start, length, *, first_page=0):
    """Read a lane-aligned token range, concatenating across physical pages.

    The scalar offset of an SWA subslot is expressed separately in pages.
    Static strips can use a whole page at once. For a traced strip start,
    one lane tile always fits since the page and start are lane-aligned.
    """
    page_size = ring.shape[-1]
    assert length > 0 and length % LANE == page_size % LANE == 0
    parts = []
    if isinstance(start, int):
        assert start >= 0 and start % LANE == 0
        page, col = divmod(start, page_size)
        while length:
            take = min(length, page_size - col)
            parts.append(
                ring[slot, first_page + page, pl.ds(off, rows), pl.ds(col, take)]
            )
            length -= take
            page += 1
            col = 0
    else:
        for t in range(0, length, LANE):
            page = (start + t) // page_size
            col = pl.multiple_of((start + t) % page_size, LANE)
            parts.append(
                ring[slot, first_page + page, pl.ds(off, rows), pl.ds(col, LANE)]
            )
    return parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=1)


def load_heads(ring, slot, start, length, heads, words_per_head, dtype, *, value):
    """Read the K or V half of each interleaved head in original head order."""
    return jnp.concatenate(
        [
            pltpu.bitcast(
                load_words(
                    ring,
                    slot,
                    (2 * h + int(value)) * words_per_head,
                    words_per_head,
                    start,
                    length,
                ),
                dtype,
            )
            for h in range(heads)
        ],
        axis=0,
    )
