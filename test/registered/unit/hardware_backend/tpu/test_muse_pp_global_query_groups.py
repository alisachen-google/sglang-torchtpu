# SPDX-License-Identifier: Apache-2.0
"""Selection and row coverage for global PP query tail groups."""

from dataclasses import replace
from unittest.mock import patch

import jax.numpy as jnp
import numpy as np
import pytest

from sglang.test.ci.ci_register import register_tpu_ci
from sglang_tpu import pallas_export
from sglang_tpu.attention.pallas.batched_rpa import configs, transposed
from sglang_tpu.megakernels.muse_megakernel.prefill.pp import rpa, stage

register_tpu_ci(
    est_time=10,
    suite="stage-a-test-tpu-unit",
    labels=["singlehost", "muse-spark-open-816b-a42b", "pp", "smoke"],
    chips=1,
)


@pytest.fixture(autouse=True)
def _cpu_export():
    with (
        patch.object(pallas_export, "get_pallas_tpu_device_kind", return_value="TPU7x"),
        pallas_export.tpu_info_for_cpu_export(),
    ):
        yield


def _config(rows=2048, capacity=4, window=None):
    return rpa.sprpa.rpa_configs(
        num_q_heads=16,
        num_kv_heads=2,
        head_dim=64,
        total_q_tokens=rows,
        num_seqs=capacity,
        num_page_indices=capacity * 4096,
        dtype_q=jnp.dtype(jnp.bfloat16),
        dtype_kv=jnp.dtype(jnp.float8_e4m3fn),
        page_size=256,
        sm_scale=0.125,
        sliding_window=window,
        vmem_limit_bytes=64 * 2**20,
        blocks=stage.RPA_BLOCKS[int(window is not None)],
    )


def _executed(cfg, live):
    group = transposed.skip_group_tokens(cfg)
    return np.where(
        live <= transposed.skip_pad_q_max_rows(cfg),
        -(-live // group) * group,
        cfg.bq_sz,
    )


@pytest.mark.parametrize("rows", [1024, 2048, 3072, 4096, 8192])
@pytest.mark.parametrize("capacity", [1, 3, 16])
def test_global_query_groups(rows, capacity):
    cfg = _config(rows, capacity)
    serve = rpa._global_query_groups(cfg)
    pp = replace(cfg, serve=serve)
    assert pp.use_transposed and transposed.skips_pad_q(pp)
    assert serve == replace(
        cfg.serve, skip_pad_q_group=128, skip_pad_q_max_live_fraction=0.75
    )
    assert transposed.skip_group_tokens(pp) == 4 * cfg.bq_c_sz
    assert transposed.skip_pad_q_max_rows(cfg) == 512
    assert transposed.skip_pad_q_max_rows(pp) == 768
    live = np.arange(1, cfg.bq_sz + 1)
    after = _executed(pp, live)
    assert np.all(
        (live <= after) & (after <= _executed(cfg, live)) & (after <= cfg.bq_sz)
    )
    assert np.all(after % cfg.bq_c_sz == 0)
    np.testing.assert_array_equal(
        after[np.array([1, 128, 129, 512, 513, 768, 769, 1024]) - 1],
        [128, 128, 256, 512, 640, 768, 1024, 1024],
    )


@pytest.mark.parametrize(
    "override",
    [
        {"skip_pad_q": False},
        {"skip_pad_q_group": 64},
        {"skip_pad_q_group": 192},
        {"transposed": False},
        {"skip_pad_q_max_live_fraction": 0.25},
    ],
)
def test_respect_existing_policy(override):
    cfg = _config()
    cfg = replace(cfg, serve=replace(cfg.serve, **override))
    assert rpa._global_query_groups(cfg) is cfg.serve


@pytest.mark.parametrize("size", [512, 992, 1056])
def test_other_tile_shapes(size):
    cfg = _config()
    other = replace(cfg, block=replace(cfg.block, bq_sz=size))
    assert rpa._global_query_groups(other) is other.serve


def test_sliding_window_and_smaller_compute_blocks():
    cfg = _config(window=stage.WINDOW)
    assert rpa._global_query_groups(cfg) is cfg.serve
    cfg = _config()
    small = replace(cfg, block=replace(cfg.block, bq_c_sz=16, bq_sz=512))
    assert rpa._global_query_groups(small).skip_pad_q_group == 64


@pytest.mark.parametrize("fraction", [0, -0.1, 1.1, float("nan")])
def test_invalid_group_fraction(fraction):
    with pytest.raises(ValueError, match="skip_pad_q_max_live_fraction"):
        replace(_config().serve, skip_pad_q_max_live_fraction=fraction)


def test_default_and_non_integral_cutoff():
    cfg = _config()
    field = "skip_pad_q_max_live_fraction"
    assert configs.OPT_IN_SERVE_DEFAULTS[field] is getattr(cfg.serve, field) is None
    selected = replace(cfg, serve=replace(cfg.serve, skip_pad_q_max_live_fraction=0.74))
    assert transposed.skip_pad_q_max_rows(selected) == 512
