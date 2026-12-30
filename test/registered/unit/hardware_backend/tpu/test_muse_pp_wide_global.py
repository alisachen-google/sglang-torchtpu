# SPDX-License-Identifier: Apache-2.0
"""Check that paired PP score tiles preserve group and triangle boundaries."""

from dataclasses import replace
from unittest.mock import patch

import jax.numpy as jnp
import pytest

from sglang.test.ci.ci_register import register_tpu_ci
from sglang_tpu import pallas_export
from sglang_tpu.attention.pallas.batched_rpa import transposed
from sglang_tpu.megakernels.muse_megakernel.prefill.pp import rpa, stage

register_tpu_ci(
    est_time=10,
    suite="stage-a-test-tpu-unit",
    labels=["singlehost", "muse-spark-open-816b-a42b", "pp", "smoke"],
    chips=1,
)


@pytest.fixture()
def tpu_info():
    with (
        patch.object(pallas_export, "get_pallas_tpu_device_kind", return_value="TPU7x"),
        pallas_export.tpu_info_for_cpu_export(),
    ):
        yield


def _config(window=None):
    return rpa.sprpa.rpa_configs(
        num_q_heads=16,
        num_kv_heads=2,
        head_dim=64,
        total_q_tokens=4096,
        num_seqs=4,
        num_page_indices=2048,
        dtype_q=jnp.dtype(jnp.bfloat16),
        dtype_kv=jnp.dtype(jnp.float8_e4m3fn),
        page_size=256,
        sm_scale=0.125,
        sliding_window=window,
        vmem_limit_bytes=64 * 2**20,
        blocks=stage.RPA_BLOCKS[int(window is not None)],
    )


def test_global_rows_and_head_lanes(tpu_info):
    cfg = _config()
    block = rpa._global_query_blocks(cfg)
    tuned = replace(cfg, block=block)
    assert block == replace(cfg.block, bq_c_sz=64)
    assert cfg.bq_c_sz == 32
    assert block.bq_c_sz * cfg.aligned_num_q_heads_per_kv_head == 512
    assert tuned.use_transposed and cfg.use_transposed
    assert tuned.acct_scratch_shape == cfg.acct_scratch_shape
    assert transposed.skip_group_tokens(tuned) == transposed.skip_group_tokens(cfg)
    assert transposed.skip_pad_q_max_rows(tuned) == transposed.skip_pad_q_max_rows(cfg)
    for length in (1, 31, 32, 33, 63, 64, 65, 511, 512, 513, 1023, 1024):
        # All original and tuned compute spans cover the same real query rows.
        def covered(b):
            return [
                i
                for start in range(0, b.bq_sz, b.bq_c_sz)
                for i in range(start, min(length, start + b.bq_c_sz))
            ]

        assert covered(block) == covered(cfg.block) == list(range(length))


def test_other_tiles_are_unchanged(tpu_info):
    cfg = _config()
    for c in (
        _config(stage.WINDOW),
        replace(
            cfg,
            serve=replace(
                cfg.serve, no_max=False, skip_pad_q=False, transposed_tri=False
            ),
        ),
        replace(
            cfg,
            serve=replace(
                cfg.serve,
                transposed=False,
                no_max=False,
                skip_pad_q=False,
                transposed_tri=False,
                transposed_out_tok=False,
            ),
        ),
        replace(cfg, block=replace(cfg.block, bq_c_sz=64)),
        replace(cfg, block=replace(cfg.block, bq_c_sz=8)),
        replace(cfg, block=replace(cfg.block, bq_sz=96)),
        replace(cfg, serve=replace(cfg.serve, skip_pad_q_group=32)),
        replace(cfg, model=replace(cfg.model, num_q_heads=24)),
    ):
        assert rpa._global_query_blocks(c) is c.block


@pytest.mark.parametrize("group", (64, 128, 256))
def test_partial_groups(tpu_info, group):
    cfg = _config()
    cfg = replace(cfg, serve=replace(cfg.serve, skip_pad_q_group=group))
    tuned = replace(cfg, block=rpa._global_query_blocks(cfg))
    assert tuned.bq_c_sz == 64
    assert transposed.skip_group_tokens(tuned) == group
    assert transposed.skip_pad_q_max_rows(tuned) == transposed.skip_pad_q_max_rows(cfg)
    assert rpa._global_query_blocks(tuned) is tuned.block


def test_triangular_mask_ranges(tpu_info):
    cfg = _config()
    tuned = replace(cfg, block=rpa._global_query_blocks(cfg))
    assert transposed.tri_offsets(cfg) == transposed.tri_offsets(tuned) == (0,)

    def ranges(c):
        for p in range(0, c.bq_sz, c.bq_c_sz):
            keys = transposed._tri_range(0, p, p + c.bq_c_sz - 1, c)
            for _ in range(c.bq_c_sz):
                yield keys

    assert list(ranges(cfg)) == list(ranges(tuned))
