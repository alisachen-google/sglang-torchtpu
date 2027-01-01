# SPDX-License-Identifier: Apache-2.0
"""Static PP tile choices and host-side coverage of both expert gathers."""

from types import SimpleNamespace

import numpy as np
import pytest

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(est_time=5, suite="stage-a-test-tpu-unit", chips=1)


@pytest.mark.parametrize("rows", [512, 1024, 2048, 8192])
def test_stage_tiles(rows):
    from sglang_tpu.megakernels.muse_megakernel.prefill.pp import stage

    assert stage.supports_rows(rows)
    knobs = stage._qkvg_knobs(rows)
    tile = knobs.get("tm", stage.ROW_ALIGN)
    assert tile == 2 * knobs["sub"] == min(rows, 1024)
    assert rows % tile == 0
    assert knobs["sub"] % knobs["xp"] == knobs["sub"] % knobs["kvx"] == 0
    assert stage._rpa_blocks(rows, False) == (min(rows, 1024), 1024)
    assert stage._rpa_blocks(rows, True) == (512, 1024)
    if rows >= 1024:
        assert knobs == stage.QKVG_KNOBS


@pytest.mark.parametrize("rows", [-1024, 0, 1, 256, 511, 513, 768, 1536, 2560])
def test_short_bucket_does_not_change_chunk_alignment(rows):
    from sglang_tpu.megakernels.muse_megakernel.prefill.pp import stage

    assert stage.ROW_ALIGN == 1024
    assert not stage.supports_rows(rows)


def test_extend_dispatch():
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang_tpu.megakernels.muse_megakernel.prefill.pp.op import MusePPStage

    batch = SimpleNamespace(forward_mode=ForwardMode.EXTEND)
    assert MusePPStage.handles(None, batch, 512)
    assert MusePPStage.handles(None, batch, 1024)
    with pytest.raises(ValueError, match="1536-token"):
        MusePPStage.handles(None, batch, 1536)
    batch.forward_mode = ForwardMode.DECODE
    assert not MusePPStage.handles(None, batch, 512)
    batch.forward_mode = ForwardMode.MIXED
    with pytest.raises(NotImplementedError, match="pure extend"):
        MusePPStage.handles(None, batch, 512)


@pytest.mark.parametrize(
    "rows,spans", [(512, [4096]), (1024, [4096, 4096]), (2048, [4096, 12288])]
)
def test_experts_cover_every_sorted_row(monkeypatch, rows, spans):
    import jax.numpy as jnp

    from sglang_tpu.megakernels.muse_megakernel.prefill.pp import experts as e

    # Give each token distinct experts and interleave rows after the sort.
    size = rows * e.TOP_K
    ids = (np.arange(size, dtype=np.int32).reshape(rows, -1) * 17) % e.N_EXPERTS
    order = np.argsort(ids, axis=None, kind="stable")
    labels = ids.ravel()[order]
    outputs = []
    seen = 0

    def gemm(x, w, counts, scales, *, tile_info, out_prev, **kwargs):
        nonlocal seen
        assert x.shape[0] == spans[len(outputs)]
        assert tile_info.out_off == seen and tile_info.out_m == size
        assert out_prev is (outputs[-1] if outputs else None)
        end = seen + len(x)
        np.testing.assert_array_equal(np.asarray(x).ravel(), order[seen:end] // e.TOP_K)
        np.testing.assert_array_equal(
            counts, np.bincount(labels[seen:end], minlength=e.N_EXPERTS)
        )
        seen = end
        outputs.append(object())
        return outputs[-1]

    def scatter(output, counts, w, scales, tiles, slots, n_out):
        assert output is outputs[-1] and seen == size
        np.testing.assert_array_equal(
            slots[:size], (order % e.TOP_K) * rows + order // e.TOP_K
        )
        return jnp.zeros(n_out, jnp.uint32)

    monkeypatch.setattr(e.PG, "gmm_pp", gemm)
    monkeypatch.setattr(e, "_w2_rp", scatter)
    monkeypatch.setattr(e, "_wsum_pallas", lambda y, *a, **kw: y)
    xe = jnp.repeat(jnp.arange(rows)[:, None], 2, axis=1)
    # The first feature traces the original row through the gather.
    monkeypatch.setattr(e, "_xe_pack_pallas", lambda x, *a: x[:, :1])
    y = e.moe_fp4(jnp.array(ids), None, xe, None, None, None, None, None, None)
    assert len(outputs) == len(spans) and y.shape == (e.TOP_K + 1, rows, 1)
