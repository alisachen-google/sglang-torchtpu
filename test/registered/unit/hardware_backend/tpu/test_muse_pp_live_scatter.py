# SPDX-License-Identifier: Apache-2.0
"""Check live-row W2 scatter, ring reuse and the exported PP output shape."""

from unittest.mock import patch

import jax
import jax.numpy as jnp
import pytest

from sglang.test.ci.ci_register import register_tpu_ci
from sglang_tpu import pallas_export
from sglang_tpu.megakernels.muse_megakernel.prefill.pp import experts as e

register_tpu_ci(est_time=15, suite="stage-a-test-tpu-unit", chips=1)


@pytest.mark.parametrize("tm", [16, 48, 192, 320])
@pytest.mark.parametrize("n", [1, 16, 64, 8192])
def test_wait_widths_and_row_layout(tm, n):
    widths = e._w2_wait_widths(tm, n)
    assert all(0 < w <= min(tm, n) for w in widths)
    for count in range(min(tm, n) + 1):
        assert sum(w for w in widths if count & w) == count
    # Each consecutive pair is stored into separate halves of the output tile.
    for j in range(0, tm, 2):
        assert e._w2_packed_row(j, tm) == j // 2
        assert e._w2_packed_row(j + 1, tm) == tm // 2 + j // 2


@pytest.mark.parametrize("buffers", [2, e.W2_NBUF, 5])
@pytest.mark.parametrize(
    "counts", [(1,), (0, 31, 0, 1), (12, 0, 768, 25, 711, 1), (3,) * 256]
)
def test_every_live_row_issued_and_drained_once(counts, buffers):
    # An expert starts on the sublane containing its first row. Adjacent
    # experts can occupy disjoint parts of the same sublane.
    tm, sub = e.FP4_W2_TILES[0], 16
    tiles = []
    m = 0
    for count in counts:
        stop = m + count
        while m < stop:
            offset = m // sub * sub
            end = min(stop, offset + tm)
            tiles.append((offset, m - offset, end - offset))
            m = end
    widths = e._w2_wait_widths(tm, m)
    pending = {}
    written = []

    def issue(tile):
        offset, lo, hi = tiles[tile]
        live = [r for r in range(tm) if lo <= r < hi]
        slot = tile % buffers
        assert slot not in pending
        pending[slot] = (tile, len(live))
        written.extend(offset + r for r in live)

    def wait(tile):
        _, lo, hi = tiles[tile]
        amount = sum(w for w in widths if (hi - lo) & w)
        assert pending.pop(tile % buffers) == (tile, amount)

    for i in range(len(tiles)):
        if i >= buffers:
            wait(i - buffers)
        assert i % buffers not in pending
        if i > 0:
            issue(i - 1)
    last = len(tiles) - 1
    issue(last)
    for age in range(buffers):
        if last >= age:
            wait(last - age)
    assert not pending
    assert written == list(range(m))


def test_trace_w2_without_scratch_slot():
    n, k = 1024 * e.TOP_K, 4096
    shape = jax.ShapeDtypeStruct
    tiles = e.TileSizes(*e.FP4_W2_TILES)
    with (
        patch.object(pallas_export, "get_pallas_tpu_device_kind", return_value="TPU7x"),
        pallas_export.tpu_info_for_cpu_export(),
    ):
        out = jax.eval_shape(
            lambda h, counts, w, scales, index: e._w2_rp(
                h, counts, w, scales, tiles, index
            ),
            shape((n, k), jnp.bfloat16),
            shape((e.N_EXPERTS,), jnp.int32),
            shape((e.N_EXPERTS, k // 8, k), jnp.int32),
            shape((e.N_EXPERTS, k // 256, k), jnp.bfloat16),
            shape((n + tiles.tile_m,), jnp.int32),
        )
    assert out.shape == (n, k // 2)
    assert out.dtype == jnp.uint32
