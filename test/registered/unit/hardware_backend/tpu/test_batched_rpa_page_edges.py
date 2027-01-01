# SPDX-License-Identifier: Apache-2.0
"""Static causal and sliding-window edge tiles of grouped KV cache reads."""

import unittest
from types import SimpleNamespace

import numpy as np

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase

register_tpu_ci(est_time=12, suite="stage-a-test-tpu-unit", chips=1)


def _config(block, window):
    return SimpleNamespace(
        model=SimpleNamespace(num_kv_heads=2, sliding_window=window, mask_value=-1e30),
        serve=SimpleNamespace(
            no_max=True,
            skip_pad_q=True,
            skip_pad_q_group=256,
            kv_cache_row0=0,
            page_size=256,
        ),
        aligned_num_q_heads_per_kv_head=8,
        aligned_kv_head_dim=64,
        bkv_sz=1024,
        bq_c_sz=32,
        bq_sz=block,
        acct_scratch_shape=(2, 80, block * 8),
    )


class TestPageEdges(CustomTestCase):
    def test_offsets(self):
        from sglang_tpu.attention.pallas.batched_rpa import transposed as tr

        for block, window, old, extra in (
            (1024, None, (0,), (-768, -512)),
            (512, None, (0, 512), (-256, 256)),
            (512, 2048, (0, 512, 2048, 2560), (-256, 2816, 256, 2304)),
            (512, 4096, (0, 512, 4096, 4608), (-256, 4864, 256, 4352)),
        ):
            cfg = _config(block, window)
            with self.subTest(block=block, window=window):
                self.assertEqual(tr.tri_offsets(cfg), old + extra)
                cfg.serve.kv_cache_row0 = 28
                self.assertEqual(tr.tri_offsets(cfg), old + extra)
                cfg.serve.kv_cache_row0 = None
                self.assertEqual(tr.tri_offsets(cfg), old)

    def test_bounds(self):
        from sglang_tpu.attention.pallas.batched_rpa import transposed as tr

        for section, field, value in (
            ("serve", "page_size", 128),
            ("model", "sliding_window", 1536),
            ("model", "num_kv_heads", 4),
            (None, "aligned_kv_head_dim", 128),
            (None, "bq_c_sz", 64),
            (None, "bq_c_sz", 16),
            (None, "bq_sz", 256),
            (None, "bkv_sz", 2048),
        ):
            cfg = _config(512, 2048)
            with self.subTest(field=field, value=value):
                setattr(getattr(cfg, section) if section else cfg, field, value)
                self.assertFalse(tr._page_tri_offsets(cfg))

    def test_real_size_tile_matches_dense_mask(self):
        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl

        from sglang_tpu.attention.pallas.batched_rpa import transposed as tr

        def program(cfg, edge=None):
            def run(k, v, q, offset, initial, out):
                out[...] = initial[...]
                if edge is None:
                    tr.tile(
                        0,
                        k[...],
                        v[...],
                        None,
                        None,
                        out,
                        q,
                        processed_q_len=jnp.maximum(0, offset[0]),
                        processed_kv_len=jnp.maximum(0, -offset[0]),
                        apply_mask=True,
                        cfgs=cfg,
                    )
                else:
                    tr.tile_tri(k[...], v[...], out, q, rel=edge, cfgs=cfg)

            shape = jax.ShapeDtypeStruct(cfg.acct_scratch_shape, jnp.float32)
            return pl.pallas_call(run, out_shape=shape, interpret=True)

        rng = np.random.default_rng(37)

        def fp8(shape):
            return jnp.asarray(rng.normal(0, 0.25, size=shape), dtype=jnp.float8_e4m3fn)

        k, v = fp8((1, 2, 64, 1024)), fp8((1, 2, 64, 1024))
        for block, window in ((1024, None), (512, None), (512, 2048)):
            cfg = _config(block, window)
            q = fp8((2, 128, block * 8))
            initial = jnp.asarray(
                rng.normal(size=cfg.acct_scratch_shape), dtype=jnp.float32
            )
            dense = program(cfg)
            for edge in tr._page_tri_offsets(cfg):
                with self.subTest(block=block, window=window, edge=edge):
                    args = (k, v, q, jnp.array([edge], jnp.int32), initial)
                    expected = np.asarray(dense(*args))
                    result = np.asarray(program(cfg, edge)(*args))
                    self.assertTrue(np.isfinite(result).all())
                    np.testing.assert_array_equal(result, expected)


if __name__ == "__main__":
    unittest.main()
