# SPDX-License-Identifier: Apache-2.0
"""Trace-time tile selection for the PP expert projections."""

from unittest.mock import patch

import pytest
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

pytest.importorskip("jax")

from sglang_tpu.megakernels.muse_megakernel.prefill.pp import experts


@pytest.mark.parametrize("tokens", [1024, 2048, 3072, 4096, 8192, 16384])
@pytest.mark.parametrize("compact", [False, True])
def test_fp4_row_tiles(tokens, compact):
    w13, w2 = experts._fp4_tiles(tokens, compact=compact)
    if compact and tokens <= 2048:
        assert w13 == (128, 4096, 2048, 32)
        assert w2 == (128, 4096, 4096, 32)
    else:
        assert (w13, w2) == (experts.FP4_W13_TILES, experts.FP4_W2_TILES)
    for tile, _, _, level in (w13, w2):
        assert tile == 4 * level
        assert level % 16 == 0


@pytest.mark.parametrize("fanout, count", [(8, 128), (4, 256), (16, 256)])
def test_expected_rows_depend_on_routing_geometry(fanout, count):
    edge = 64 * count // fanout
    with patch.multiple(experts, TOP_K=fanout, N_EXPERTS=count):
        for projection in (0, 1):
            assert experts._fp4_tiles(edge, compact=True)[projection][0] == 128
            assert experts._fp4_tiles(edge + 1, compact=True)[projection][0] == 320
