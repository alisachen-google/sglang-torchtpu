"""Serving shapes for the TP8 decoder with SAL KV. These tests run on the host."""

import unittest
from types import SimpleNamespace

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase

from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.megakernels.muse_megakernel import ops
from sglang_tpu.megakernels.muse_megakernel.common.config import MKConfig
from sglang_tpu.megakernels.muse_megakernel.common.moe_mode import MoeMode
from sglang_tpu.megakernels.muse_megakernel.common.scratch import scratch_vmem_bytes

register_tpu_ci(est_time=5, suite="stage-a-test-tpu-unit", chips=1)

_LAYERS = 62
_TP = 8
# Muse Spark at tp8: per-device heads and expert-TP intermediate slice.
_GEOMETRY = SimpleNamespace(
    hidden=8192,
    head_dim=64,
    q_heads=16,
    kv_heads=2,
    n_layers=_LAYERS,
    n_experts=256,
    top_k=8,
    expert_hidden=4096,
    inter_local=512,
    rms_eps=1e-5,
    post_eps=1e-8,
    scale_query_by=5.473,
    attn_scale=0.125,
    router_mult=0.1768,
    route_scale=1.0,
    router_eps=1e-15,
    window=2048,
    global_layers=tuple(range(1, _LAYERS, 4)),
)
_KINDS = ("fp8",) + ("fp4",) * (_LAYERS - 2) + ("fp8",)


def _config(q: int, n_req: int, moe_mode: MoeMode = "tp") -> MKConfig:
    """The served c22 decode geometry: SAL fp8 KV, 256-token pages, 15-layer expert groups."""
    mk = SimpleNamespace(
        geo=_GEOMETRY,
        tp_size=_TP,
        kinds=_KINDS,
        max_position=1048576,
        chunk_pages=ops._CHUNK_PAGES,
        kv_packed=True,
        expert_groups=ops.expert_groups_of(_KINDS, 15),
        moe_mode=moe_mode,
    )
    cfg = ops.MuseMegakernel.config(
        mk,
        rows=ops.step_rows(q * n_req, _TP, moe_mode),
        q=q,
        n_req=n_req,
        n_page_entries=n_req * 4098,
        page_size=256,
        capture=(),
        kv_sal=True,
        kv_sal_fp8=True,
    )
    return cfg.validate()


class TestMuseMegakernelServingBuckets(CustomTestCase):
    """Exercise every small serving batch, including non-power-of-two D caps."""

    def test_tp8_sal_plans_fit_the_configured_vmem_limit(self):
        with tpu_envs.SGLANG_TPU_MUSE_MK_QBLOCK.override(256):
            for q in (1, 4, 8):
                for n_req in range(1, 17):
                    with self.subTest(q=q, n_req=n_req):
                        cfg = _config(q=q, n_req=n_req)
                        self.assertGreaterEqual(cfg.rows, q * n_req)
                        self.assertTrue(cfg.ex_pair)
                        self.assertTrue(cfg.y_send_group_end)
                        self.assertEqual(cfg.expert_depth, ops._Q4_EXPERT_DEPTH)
                        self.assertIn(cfg.kv_ring_depth, (1, 3))
                        self.assertLess(cfg.kv_ring_depth, cfg.expert_depth)
                        self.assertEqual(cfg.ex_pair_odd, bool(cfg.row_tile))
                        self.assertLessEqual(
                            scratch_vmem_bytes(cfg), cfg.vmem_limit_bytes
                        )

    def test_q4_tile_boundary_and_tail(self):
        with tpu_envs.SGLANG_TPU_MUSE_MK_QBLOCK.override(256):
            for n_req, rows, tile, tail in (
                (3, 16, 0, True),
                (4, 16, 0, True),
                (5, 24, 0, False),
                (6, 24, 0, False),
                (7, 32, 16, True),
                (8, 32, 16, True),
                (14, 64, 16, True),
                (16, 64, 16, True),
                (32, 128, 16, False),
            ):
                with self.subTest(n_req=n_req):
                    cfg = _config(q=4, n_req=n_req)
                    self.assertEqual(cfg.rows, rows)
                    self.assertEqual(cfg.row_tile, tile)
                    self.assertEqual(cfg.attn_tail, tail)
                    self.assertFalse(cfg.attn_fp8_qk)
                    self.assertFalse(cfg.ex_nocomp)
                    self.assertEqual(cfg.tiled_vmem_y, 2 if tile else 0)

    def test_ep_and_non_qblock_have_separate_fallbacks(self):
        with tpu_envs.SGLANG_TPU_MUSE_MK_QBLOCK.override(256):
            ep = _config(q=4, n_req=8, moe_mode="ep")
        with tpu_envs.SGLANG_TPU_MUSE_MK_QBLOCK.override(0):
            non_qblock = _config(q=4, n_req=8)
        for cfg in (ep, non_qblock):
            self.assertFalse(cfg.ex_pair)
            self.assertFalse(cfg.ex_pair_odd)
            self.assertEqual(cfg.kv_ring_depth, 0)
            self.assertIn(cfg.expert_depth, (1, 3))
            self.assertFalse(cfg.attn_fp8_qk)
            self.assertFalse(cfg.attn_tail)
        self.assertFalse(ep.y_send_group_end)
        self.assertTrue(non_qblock.y_send_group_end)


if __name__ == "__main__":
    unittest.main()
