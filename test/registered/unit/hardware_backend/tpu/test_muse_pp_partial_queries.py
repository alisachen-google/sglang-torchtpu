# SPDX-License-Identifier: Apache-2.0
"""Query tiles in the PP prefill stage, including the last group of a sequence."""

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


def _config(window, rows=2048, capacity=4):
    with (
        patch.object(pallas_export, "get_pallas_tpu_device_kind", return_value="TPU7x"),
        pallas_export.tpu_info_for_cpu_export(),
    ):
        return rpa.sprpa.rpa_configs(
            num_q_heads=16,
            num_kv_heads=2,
            head_dim=64,
            total_q_tokens=rows,
            num_seqs=capacity,
            num_page_indices=2048,
            dtype_q=jnp.dtype(jnp.bfloat16),
            dtype_kv=jnp.dtype(jnp.float8_e4m3fn),
            page_size=256,
            sm_scale=0.125,
            sliding_window=window,
            vmem_limit_bytes=64 * 2**20,
            blocks=stage.RPA_BLOCKS[int(window is not None)],
        )


@pytest.mark.parametrize("window", [None, stage.WINDOW])
def test_partial_query_coverage(window):
    cfg = _config(window)
    pp = replace(cfg, serve=rpa._pp_serve_config(cfg, 4, True, 1e-6))
    assert pp.block == cfg.block and pp.model == cfg.model
    assert pp.serve.kv_cache_row0 == 4
    assert pp.serve.skip_zero_roll_stitch and pp.serve.out_head_norm_eps == 1e-6
    assert cfg.serve.skip_pad_q_group == 256
    assert transposed.skips_pad_q(pp)
    group = transposed.skip_group_tokens(pp)
    assert group == pp.bq_c_sz == 32
    assert pp.bq_sz % group == 0
    prior = replace(pp, serve=replace(pp.serve, skip_pad_q_group=2 * group))
    assert transposed.skip_pad_q_max_rows(prior) == transposed.skip_pad_q_max_rows(pp)
    # Exhaust all tail lengths, including non-aligned ends of packed sequences.
    for length in range(1, pp.bq_sz + 1):
        old, new = (_computed_rows(c, length) for c in (cfg, pp))
        paired = _computed_rows(prior, length)
        assert length <= new <= paired <= old <= pp.bq_sz
        assert paired - new in (0, group)
        if length <= pp.bq_sz // 2:
            assert new - length < group
        else:
            assert new == pp.bq_sz
    for groups in range(1, pp.bq_sz // (2 * group) + 1):
        end = groups * group
        assert _computed_rows(pp, end) == end
        assert _computed_rows(prior, end) == end + groups % 2 * group
    assert _computed_rows(pp, group) < _computed_rows(cfg, group)


def _computed_rows(cfg, length):
    if transposed.skips_pad_q(cfg) and length <= transposed.skip_pad_q_max_rows(cfg):
        group = transposed.skip_group_tokens(cfg)
        return -(-length // group) * group
    return cfg.bq_sz


def test_finer_groups_are_preserved():
    cfg = _config(None)
    cfg = replace(cfg, serve=replace(cfg.serve, skip_pad_q_group=cfg.bq_c_sz // 2))
    assert (
        rpa._pp_serve_config(cfg, 0, False, None).skip_pad_q_group == cfg.bq_c_sz // 2
    )


@pytest.mark.parametrize("window", [None, stage.WINDOW])
@pytest.mark.parametrize("capacity", [1, 2, 4, 16])
@pytest.mark.parametrize("rows", [1024, 2048, 4096, 8192])
def test_group_selection_by_compiled_shape(window, capacity, rows):
    cfg = _config(window, rows, capacity)
    active = rows <= 2048 and capacity > 1
    serve = rpa._pp_serve_config(cfg, 0, True, None)
    assert serve.skip_pad_q_group == (
        cfg.bq_c_sz if active else cfg.serve.skip_pad_q_group
    )
    assert replace(serve, skip_pad_q_group=256) == replace(
        cfg.serve, kv_cache_row0=0, skip_zero_roll_stitch=True
    )


@pytest.mark.parametrize("window", [None, stage.WINDOW])
def test_disabled_grouping_is_preserved(window):
    cfg = _config(window)
    cfg = replace(cfg, serve=replace(cfg.serve, skip_pad_q=False))
    assert rpa._pp_serve_config(cfg, 0, False, None).skip_pad_q_group == 256
