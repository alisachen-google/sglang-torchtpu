# SPDX-License-Identifier: Apache-2.0
"""Trace both output projection layouts with the actual Muse PP dimensions."""

from unittest.mock import patch

import jax
import pytest

from sglang.test.ci.ci_register import register_tpu_ci
from sglang_tpu.megakernels.muse_megakernel.prefill.pp import kernels as k
from sglang_tpu.megakernels.muse_megakernel.prefill.pp import stage

register_tpu_ci(
    est_time=10,
    suite="stage-a-test-tpu-unit",
    labels=["singlehost", "muse-spark-open-816b-a42b", "pp", "smoke"],
    chips=1,
)


@pytest.mark.parametrize(
    "rows, fused",
    [(1024, False), (2048, False), (3072, False), (4096, True), (8192, True)],
)
def test_projection_layout(rows, fused):
    # Shapes are abstract. Trace the real Pallas calls without materializing
    # a full checkpoint or substituting a numerical stub for either kernel.
    spec = jax.ShapeDtypeStruct
    words = k.Q_HEADS // k.KV_HEADS // 2
    groups = [spec((k.KV_GROUP, rows, words, 2, 128), k.BF16)] * k.N_KV_GROUPS
    gate = spec((rows, k.QD), k.BF16)
    weights = spec((2, k.QD, k.HIDDEN), k.FP8)
    small = spec((14, k.HIDDEN), k.F32)
    stream = spec((rows, k.HIDDEN), k.F32)
    router = spec((k.HIDDEN, k.N_EXPERTS), k.BF16)
    with (
        patch.object(stage, "_ogate_pallas", wraps=k._ogate_pallas) as standalone,
        patch.object(stage, "_dot_res_ws_pallas", wraps=k._dot_res_ws_pallas) as dot,
    ):
        out = jax.eval_shape(
            lambda *xs: stage._project_attention(*xs[:3], 1, *xs[3:]),
            groups,
            gate,
            weights,
            small,
            stream,
            router,
        )
    assert standalone.call_count == int(not fused)
    dot.assert_called_once()
    args, kwargs = dot.call_args
    assert (kwargs["og"] is not None) == fused
    assert (args[0] is None) == (args[1] is None) == fused
    assert args[3] == 1
    assert tuple(out) == (
        stream,
        spec((rows, k.HIDDEN), k.FP8),
        spec((rows, 1), k.F32),
        spec((rows, k.N_EXPERTS), k.F32),
    )
