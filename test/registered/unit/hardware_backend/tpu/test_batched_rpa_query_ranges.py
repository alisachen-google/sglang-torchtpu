# SPDX-License-Identifier: Apache-2.0
"""Partial-query coverage of the transposed RPA tile on a CPU."""

import unittest
from types import SimpleNamespace

import numpy as np

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase

register_tpu_ci(est_time=12, suite="stage-a-test-tpu-unit", chips=1)


def _config():
    return SimpleNamespace(
        model=SimpleNamespace(num_kv_heads=2, sliding_window=None, mask_value=-1e30),
        serve=SimpleNamespace(
            no_max=True, skip_pad_q=True, skip_pad_q_group=256, skip_full_tile_mask=True
        ),
        aligned_num_q_heads_per_kv_head=8,
        aligned_kv_head_dim=64,
        bkv_sz=1024,
        bq_c_sz=32,
        bq_sz=1024,
        acct_scratch_shape=(2, 72, 8192),
    )


class TestPartialQueryRanges(CustomTestCase):
    def test_bounds(self):
        from sglang_tpu.attention.pallas.batched_rpa import transposed

        cfg = _config()
        self.assertEqual(transposed.skip_pad_q_max_rows(cfg, apply_mask=False), 896)
        self.assertEqual(transposed.skip_pad_q_max_rows(cfg, apply_mask=True), 512)
        for field, value in (
            ("bq_c_sz", 16),  # too many compute blocks
            ("bq_c_sz", 64),  # too many lanes per dot
            ("bkv_sz", 2048),
            ("aligned_kv_head_dim", 128),
        ):
            with self.subTest(field=field, value=value):
                cfg = _config()
                setattr(cfg, field, value)
                self.assertEqual(
                    transposed.skip_pad_q_max_rows(cfg, apply_mask=False), 512
                )

        cfg = _config()
        cfg.model.sliding_window = 2048
        self.assertEqual(transposed.skip_pad_q_max_rows(cfg, apply_mask=False), 512)
        cfg.bq_sz = 512
        self.assertFalse(transposed.skips_pad_q(cfg))

    def test_small_global_tile_is_static_only(self):
        from sglang_tpu.attention.pallas.batched_rpa import transposed

        cfg = _config()
        cfg.bq_sz = 512
        self.assertTrue(transposed.skips_pad_q(cfg))
        self.assertEqual(transposed.skip_pad_q_max_rows(cfg, apply_mask=False), 384)
        self.assertEqual(transposed.skip_pad_q_max_rows(cfg, apply_mask=True), 0)
        cfg.serve.skip_full_tile_mask = False
        self.assertFalse(transposed.skips_pad_q(cfg))
        cfg.serve.skip_full_tile_mask = True
        cfg.serve.skip_pad_q = False
        self.assertFalse(transposed.skips_pad_q(cfg))
        cfg.serve.skip_pad_q = True
        cfg.model.sliding_window = 2048
        self.assertFalse(transposed.skips_pad_q(cfg))
        cfg.model.sliding_window = None
        cfg.bq_c_sz = 64
        self.assertFalse(transposed.skips_pad_q(cfg))
        cfg.bq_c_sz = 32
        cfg.bq_sz = 256
        self.assertFalse(transposed.skips_pad_q(cfg))

    def test_live_rows_and_skipped_accumulators(self):
        self._check_live_rows(1024, ((False, 128, 896), (True, 256, 512)))

    def test_two_groups_live_rows_and_skipped_accumulators(self):
        self._check_live_rows(512, ((False, 128, 384), (True, 256, 0)))

    def _check_live_rows(self, block, cases):
        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl

        from sglang_tpu.attention.pallas.batched_rpa import transposed

        cfg = _config()
        cfg.bq_sz = block
        cfg.acct_scratch_shape = (2, 72, block * cfg.aligned_num_q_heads_per_kv_head)
        rng = np.random.default_rng(47)
        shape = cfg.acct_scratch_shape
        heads = cfg.aligned_num_q_heads_per_kv_head

        def fp8(dims):
            return jnp.asarray(rng.normal(0, 0.1, size=dims), dtype=jnp.float8_e4m3fn)

        def program(mask):
            def run(k, v, q, count, initial, out):
                out[...] = initial[...]
                n = count[0]
                limit = transposed.skip_pad_q_max_rows(cfg, apply_mask=mask)

                def tile(rows=None):
                    transposed.tile(
                        0,
                        k[...],
                        v[...],
                        None,
                        None,
                        out,
                        q,
                        processed_q_len=jnp.int32(0),
                        processed_kv_len=jnp.int32(13),
                        apply_mask=mask,
                        cfgs=cfg,
                        q_rows=rows,
                    )

                if not limit:
                    return tile()
                pl.when(n <= limit)(lambda: tile(n))
                pl.when(n > limit)(tile)

            return pl.pallas_call(
                run, out_shape=jax.ShapeDtypeStruct(shape, jnp.float32), interpret=True
            )

        with jax.default_device(jax.devices("cpu")[0]):
            k, v = (fp8((1, 2, 64, 1024)) for _ in range(2))
            q = fp8((2, 128, shape[-1]))
            initial = jnp.array(rng.normal(size=shape), dtype=jnp.float32)
            for mask, width, limit in cases:
                run = program(mask)
                full = np.asarray(run(k, v, q, jnp.array([block]), initial))
                self.assertTrue(np.isfinite(full).all())
                counts = {1, block - 1, block, block + 1, block * 2}
                for boundary in range(width, limit + 1, width):
                    counts.update((boundary - 1, boundary, boundary + 1))
                for count in sorted(counts):
                    with self.subTest(mask=mask, count=count):
                        got = np.asarray(run(k, v, q, jnp.array([count]), initial))
                        rows = -(-count // width) * width if count <= limit else block
                        used = rows * heads
                        np.testing.assert_array_equal(got[..., :used], full[..., :used])
                        np.testing.assert_array_equal(
                            got[..., used:], initial[..., used:]
                        )


if __name__ == "__main__":
    unittest.main()
