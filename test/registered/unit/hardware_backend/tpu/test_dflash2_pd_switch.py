# SPDX-License-Identifier: Apache-2.0
"""The complete DFlash2 worker and the existing step kernels are exclusive."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.experimental.speculative import block_spec_worker as block
from sglang_tpu.experimental.speculative.dflash import dflash_draft_worker as draft


@pytest.mark.parametrize(
    "selected",
    [None, "DRAFT_MEGAKERNEL", "FUSED_HEAD_TOPK", "FUSED_KV_WRITER", "FP8_DRAFT"],
)
def test_do_not_install_two_weight_formats_or_writers(monkeypatch, selected):
    monkeypatch.setattr(draft, "is_dflash2_megakernel_enabled", lambda: True)
    for opt in ("DRAFT_MEGAKERNEL", "FUSED_HEAD_TOPK", "FUSED_KV_WRITER", "FP8_DRAFT"):
        monkeypatch.setattr(
            getattr(tpu_envs, "SGLANG_TPU_DFLASH_" + opt),
            "get",
            lambda k=opt: k == selected,
        )
    if selected:
        with pytest.raises(ValueError, match="complete DFlash2"):
            draft._step_kernel_flags(draft_model=None, draft_config=None)
    else:
        assert draft._step_kernel_flags(draft_model=None, draft_config=None) == (
            False,
            False,
        )


@pytest.mark.parametrize(
    "role,spill,sidecar",
    [
        ("decode", True, True),
        ("decode", False, False),
        ("null", True, False),
        ("null", False, False),
    ],
)
def test_fused_ring_only_exposes_an_ingress_pool_for_remote_offload(
    monkeypatch, role, spill, sidecar
):
    worker = object.__new__(block.TpuBlockSpecWorker)
    worker._block_draft_worker = SimpleNamespace(
        kv_ring=None, dflash2_megakernel=object()
    )
    worker._draft_runner = SimpleNamespace(model_config=object())
    monkeypatch.setattr(
        block, "get_disagg", lambda: SimpleNamespace(disaggregation_mode=role)
    )
    monkeypatch.setattr(
        tpu_envs.SGLANG_ENABLE_PREFILL_KV_OFFLOAD_TO_DECODE_DRAM, "get", lambda: spill
    )
    pool = SimpleNamespace(swa_kv_pool=SimpleNamespace())
    original = SimpleNamespace(device_pools=(pool,))
    with patch.object(
        block.TpuSpecWorker, "_build_hicache_draft_plan", return_value=original
    ) as parent:
        plan = worker._build_hicache_draft_plan()
    if sidecar:
        parent.assert_called_once()
        assert plan is original
        assert pool._draft_model_config is worker._draft_runner.model_config
        assert pool.swa_kv_pool._draft_model_config is worker._draft_runner.model_config
    else:
        parent.assert_not_called()
        assert not plan.device_pools
        assert not hasattr(pool, "_draft_model_config")
