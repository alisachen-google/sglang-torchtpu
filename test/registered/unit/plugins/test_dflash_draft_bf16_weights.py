# SPDX-License-Identifier: Apache-2.0
"""The fused DFlash2 draft kernels on bf16 weights, the draft as it ships.

- Config: every serving bucket validates with bf16 weights and stays inside the VMEM
  budget; the tile schedule is the fp8 one.
- The megakernel's weight stream and dot (``_DFlashWeightStream``,
  ``_dot_all_rows_sub``), run through Pallas ``interpret=True``: a bf16 tile takes two
  ring slots and the product equals the plain bf16 x bf16 product.
- The fused KV writer end to end (``interpret=True``) against the reference used for
  the fp8 path, with bf16 weights and scales of one.
"""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

import numpy as np

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

try:
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    _HAS_JAX = True
except ImportError:
    _HAS_JAX = False

MIB = 1024 * 1024


def _sibling(name: str):
    """A test module beside this one (the directory is not a package)."""
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).with_name(f"{name}.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless(_HAS_JAX, "requires jax")
class TestBf16Config(CustomTestCase):
    def test_every_bucket_validates_inside_the_vmem_budget(self):
        from sglang_tpu.megakernels.dflash_megakernel.config import (
            DFLASH_RING_SLOT_BYTES,
            DFlashMKConfig,
            dflash_vmem_budget_bytes,
        )

        for block_size, max_req in ((4, 16), (8, 8)):
            for b in range(1, max_req + 1):
                with self.subTest(block_size=block_size, b=b):
                    cfg = DFlashMKConfig.for_muse_spark(
                        b=b, block_size=block_size, weight_dtype="bfloat16"
                    )
                    fp8 = DFlashMKConfig.for_muse_spark(b=b, block_size=block_size)
                    # 8 slots of 4 MiB hold 4 bf16 tiles, 3 prefetched ahead.
                    self.assertEqual((cfg.ring_slots, cfg.tile_slots), (8, 4))
                    self.assertEqual(cfg.stream_depth, 3)
                    self.assertEqual(cfg.weight_k_per_word, 2)
                    self.assertEqual((fp8.ring_slots, fp8.tile_slots), (6, 6))
                    budget = dflash_vmem_budget_bytes(cfg)
                    self.assertEqual(
                        budget - dflash_vmem_budget_bytes(fp8),
                        2 * DFLASH_RING_SLOT_BYTES,
                    )
                    self.assertLessEqual(budget, 48 * MIB)

    def test_the_tile_schedule_is_the_fp8_one(self):
        from sglang_tpu.megakernels.dflash_megakernel.config import DFlashMKConfig
        from sglang_tpu.megakernels.dflash_megakernel.weights import (
            dflash_layer_tiles,
        )

        for b in (1, 8, 16):
            bf16 = DFlashMKConfig.for_muse_spark(b=b, weight_dtype="bfloat16")
            fp8 = DFlashMKConfig.for_muse_spark(b=b)
            self.assertEqual(dflash_layer_tiles(bf16), dflash_layer_tiles(fp8))

    def test_unknown_weight_dtype_and_odd_ring_are_rejected(self):
        from sglang_tpu.megakernels.dflash_megakernel.config import DFlashMKConfig

        with self.assertRaises(ValueError):
            DFlashMKConfig.for_muse_spark(b=1, weight_dtype="int8")
        with self.assertRaises(ValueError):
            DFlashMKConfig.for_muse_spark(b=1, weight_dtype="bfloat16", ring_slots=7)
        with self.assertRaises(ValueError):
            # 4 tile slots cannot prefetch 4 tiles ahead.
            DFlashMKConfig.for_muse_spark(b=1, weight_dtype="bfloat16", stream_depth=4)


@unittest.skipUnless(_HAS_JAX, "requires jax")
class TestBf16WeightStream(CustomTestCase):
    """The stream and the dot as the megakernel runs them, on a two-tile schedule:
    one tile of 8192 contraction rows (two ring slots) and one of 1024 (one slot)."""

    def _run(self, weight_dtype, rows):
        from sglang_tpu.megakernels.dflash_megakernel.config import (
            DFLASH_RING_SLOT_K_U32,
            DFLASH_RING_SLOT_N,
            DFlashMKConfig,
        )
        from sglang_tpu.megakernels.dflash_megakernel.kernel import (
            _DFlashWeightStream,
            _dot_all_rows_sub,
        )
        from sglang_tpu.megakernels.dflash_megakernel.weights import DFlashTile

        cfg = DFlashMKConfig.for_muse_spark(
            b=rows // 4, tp=1, emb_is_partial=False, weight_dtype=weight_dtype
        )
        self.assertEqual(cfg.rows, rows)
        rng = np.random.default_rng(rows)
        np_dtype = jnp.bfloat16 if weight_dtype == "bfloat16" else jnp.float8_e4m3fn
        tn = 512
        # Five tiles of 8192 contraction rows, so with 4 tile slots the fifth reuses
        # the first one's slots, then a tile of 1024 rows that fills one slot.
        big = jnp.asarray(rng.normal(0.0, 0.5, (8192, 5 * tn)), dtype=np_dtype)
        small = jnp.asarray(rng.normal(0.0, 0.5, (1024, tn)), dtype=np_dtype)
        lhs_big = jnp.asarray(rng.normal(0.0, 0.5, (rows, 8192)), dtype=jnp.bfloat16)
        lhs_small = jnp.asarray(rng.normal(0.0, 0.5, (rows, 1024)), dtype=jnp.bfloat16)
        scale = jnp.ones((1, 5 * tn), jnp.float32)
        tiles = tuple(
            DFlashTile("gate_up", 8192, i * tn, tn, i, 0, False, False)
            for i in range(5)
        ) + (DFlashTile("o", 1024, 0, tn, 0, 0, False, False),)
        cfg1 = cfg
        tn_sub = 256

        def kernel(lhs_b, lhs_s, sc, big_hbm, small_hbm, out_b, out_s, ring, sems):
            stream_cfg = type(
                "Cfg",
                (),
                {
                    "ring_slots": cfg1.ring_slots,
                    "stream_depth": cfg1.stream_depth,
                    "n_layers": 1,
                    "tp": 1,
                    "hidden_local": cfg1.hidden_local,
                    "conv_proj_local": cfg1.conv_proj_local,
                    "weight_k_per_word": cfg1.weight_k_per_word,
                    "slots_per_tile": cfg1.slots_per_tile,
                    "tile_slots": cfg1.tile_slots,
                },
            )()
            ws = _DFlashWeightStream(
                cfg=stream_cfg,
                weights={"gate_up": (big_hbm,), "o": (small_hbm,)},
                ring=ring,
                sems=sems,
                tiles=tiles,
                me=0,
            )
            ws.prologue()
            for t, tile in enumerate(tiles):
                w_slot = ws.wait(0, t)
                lhs_ref, out_ref = (
                    (lhs_b, out_b) if tile.k_dim == 8192 else (lhs_s, out_s)
                )
                for n_off in range(0, tile.tn, tn_sub):
                    out_ref[:, pl.ds(tile.n0 + n_off, tn_sub)] = _dot_all_rows_sub(
                        lhs_ref,
                        w_slot,
                        sc[:, pl.ds(tile.n0, tile.tn)],
                        k_dim=tile.k_dim,
                        n_off=n_off,
                        tn_sub=tn_sub,
                        rows=rows,
                    )
                ws.refill(0, t)

        out_b, out_s = pl.pallas_call(
            kernel,
            out_shape=(
                jax.ShapeDtypeStruct((rows, 5 * tn), jnp.float32),
                jax.ShapeDtypeStruct((rows, tn), jnp.float32),
            ),
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.VMEM),
                pl.BlockSpec(memory_space=pltpu.VMEM),
                pl.BlockSpec(memory_space=pltpu.VMEM),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=(
                pl.BlockSpec(memory_space=pltpu.VMEM),
                pl.BlockSpec(memory_space=pltpu.VMEM),
            ),
            scratch_shapes=[
                pltpu.VMEM(
                    (cfg.ring_slots, DFLASH_RING_SLOT_K_U32, DFLASH_RING_SLOT_N),
                    jnp.uint32,
                ),
                pltpu.SemaphoreType.DMA((cfg.ring_slots,)),
            ],
            interpret=True,
        )(lhs_big, lhs_small, scale, big, small)
        ref_b = np.asarray(lhs_big, np.float32) @ np.asarray(big, np.float32)
        ref_s = np.asarray(lhs_small, np.float32) @ np.asarray(small, np.float32)
        return np.asarray(out_b), np.asarray(out_s), ref_b, ref_s

    def test_sliced_conv_preserves_both_sides_at_expansion(self):
        from sglang_tpu.megakernels.muse_megakernel.common.packing import (
            _pack_bf16x2,
            _unpack_bf16x2,
        )

        # A rank owns 256 columns. The first four ranks form side 0, the
        # other four side 1. Include exact ties of both rounding parities.
        rng = np.random.default_rng(57)
        deltas = rng.standard_normal((8, 2048), dtype=np.float32)
        deltas[0, :4] = [1 + 2**-8, 1 + 3 * 2**-8, -1 - 2**-8, -1 - 3 * 2**-8]
        original = jnp.asarray(deltas)
        shards = original.reshape(8, 8, 256).transpose(1, 0, 2)
        gathered = _unpack_bf16x2(_pack_bf16x2(shards))
        for side in (0, 1):
            got = gathered[side * 4 : side * 4 + 4].transpose(1, 0, 2).reshape(8, 1024)
            # _expand_conv_delta_512 casts the unsliced FP32 deltas to
            # BF16 before expanding the groups.
            want = original[:, side * 1024 : side * 1024 + 1024].astype(jnp.bfloat16)
            np.testing.assert_array_equal(got, want.astype(jnp.float32))

    def test_bf16_tiles_over_two_slots_give_the_plain_product(self):
        for rows in (8, 48):  # 256 and 128 contraction rows a step
            with self.subTest(rows=rows):
                out_b, out_s, ref_b, ref_s = self._run("bfloat16", rows)
                # f32 sums in another order: equal to rounding of the sum.
                np.testing.assert_allclose(out_b, ref_b, rtol=2e-5, atol=2e-4)
                np.testing.assert_allclose(out_s, ref_s, rtol=2e-5, atol=2e-4)

    def test_fp8_tiles_are_unchanged(self):
        out_b, out_s, ref_b, ref_s = self._run("fp8_e4m3", 8)
        np.testing.assert_allclose(out_b, ref_b, rtol=2e-5, atol=2e-4)
        np.testing.assert_allclose(out_s, ref_s, rtol=2e-5, atol=2e-4)


@unittest.skipUnless(_HAS_JAX, "requires jax")
class TestBf16KvWriter(CustomTestCase):
    def test_spec_budget_with_bf16_weights(self):
        from sglang_tpu.megakernels.dflash_megakernel.kv_writer import (
            make_kv_writer_spec,
        )

        kwargs = dict(
            rows=64,
            k_fc=5120,
            hidden=8192,
            num_layers=5,
            qkv_width=1280,
            q_size=1024,
            kv_size=128,
            head_dim=128,
            tp=8,
        )
        fp8 = make_kv_writer_spec(**kwargs)
        bf16 = make_kv_writer_spec(**kwargs, weight_bytes=2)
        self.assertEqual((fp8.fc_ring_slots, fp8.fc_prefetch), (6, 4))
        self.assertEqual((bf16.fc_ring_slots, bf16.fc_prefetch), (4, 3))
        self.assertEqual(bf16.kv_weights_bytes, 2 * fp8.kv_weights_bytes)
        self.assertEqual(bf16.fc_ring_bytes, 4 * 5120 * 512 * 2)
        # Ring + K/V slices: 40 MiB of the 56 MiB scoped limit.
        self.assertLessEqual(bf16.fc_ring_bytes + bf16.kv_weights_bytes, 40 * MIB)
        with self.assertRaises(ValueError):
            make_kv_writer_spec(**kwargs, weight_bytes=4)

    def test_mixed_weight_dtypes_are_refused(self):
        from sglang_tpu.megakernels.dflash_megakernel.kv_writer import _weight_bytes

        fp8 = jnp.zeros((8, 8), jnp.float8_e4m3fn)
        bf16 = jnp.zeros((8, 8), jnp.bfloat16)
        self.assertEqual(_weight_bytes(fp8, [fp8]), 1)
        self.assertEqual(_weight_bytes(bf16, [bf16, bf16]), 2)
        with self.assertRaises(NotImplementedError):
            _weight_bytes(bf16, [fp8])

    def test_interpret_matches_the_reference(self):
        _reference_kv_write = _sibling("test_dflash_kv_writer")._reference_kv_write

        from sglang_tpu.megakernels.dflash_megakernel.kv_writer import dflash_kv_writer

        rng = np.random.default_rng(23)
        num_layers = 2
        k_fc = 1024  # two contraction chunks of 512 in the fc dot
        hidden = 1024  # and in the K/V dot
        q_size = 256
        kv_size = 128
        head_dim = 128
        num_pages = 4
        page_size = 16
        rms_eps = 1e-5
        rows = 8
        fc_w = jnp.asarray(rng.normal(0.0, 0.03, (k_fc, hidden)), dtype=jnp.bfloat16)
        fc_s = jnp.ones((1, hidden), jnp.float32)
        hidden_norm_w = jnp.asarray(
            1.0 + rng.normal(0.0, 0.05, (hidden,)), dtype=jnp.bfloat16
        )
        width = q_size + 2 * kv_size
        qkv_w = [
            jnp.asarray(rng.normal(0.0, 0.03, (hidden, width)), dtype=jnp.bfloat16)
            for _ in range(num_layers)
        ]
        qkv_s = [jnp.ones((1, width), jnp.float32) for _ in range(num_layers)]
        k_norm_w = [
            jnp.asarray(1.0 + rng.normal(0.0, 0.05, (head_dim,)), dtype=jnp.bfloat16)
            for _ in range(num_layers)
        ]
        aux = jnp.asarray(rng.normal(0.0, 0.3, (rows, k_fc)), dtype=jnp.bfloat16)
        angles = rng.uniform(-3.0, 3.0, (rows, 1, head_dim // 2)).astype(np.float32)
        cos = jnp.asarray(np.cos(angles), dtype=jnp.bfloat16)
        sin = jnp.asarray(np.sin(angles), dtype=jnp.bfloat16)
        dst_starts = np.array([18, 32, 40, 0], dtype=np.int32)
        src_starts = np.array([0, 3, 4, 0], dtype=np.int32)
        span_lens = np.array([3, 2, 2, 0], dtype=np.int32)
        for kv_dtype, kv_packing in ((jnp.float8_e4m3fn, 4), (jnp.bfloat16, 2)):
            with self.subTest(kv_dtype=kv_dtype):
                kv_init = [
                    jnp.asarray(
                        rng.normal(
                            0.0, 0.5, (num_pages, page_size, 1, kv_packing, head_dim)
                        ),
                        dtype=kv_dtype,
                    )
                    for _ in range(num_layers)
                ]
                got_bufs, got_tail = dflash_kv_writer(
                    {
                        "fc_w": fc_w,
                        "fc_s": fc_s,
                        "hidden_norm_w": hidden_norm_w,
                        "qkv_w": qkv_w,
                        "qkv_s": qkv_s,
                        "k_norm_w": k_norm_w,
                    },
                    {
                        "aux": aux,
                        "dst_starts": jnp.asarray(dst_starts),
                        "src_starts": jnp.asarray(src_starts),
                        "span_lens": jnp.asarray(span_lens),
                        "cos": cos,
                        "sin": sin,
                    },
                    [jnp.array(b) for b in kv_init],
                    max_span_len=4,
                    q_size=q_size,
                    kv_size=kv_size,
                    head_dim=head_dim,
                    rms_eps=rms_eps,
                    tp=1,
                    fc_prefetch=1,
                    return_fence_tail=True,
                    interpret=True,
                )
                ref_bufs, ref_tail = _reference_kv_write(
                    aux=aux,
                    dst_starts=dst_starts,
                    src_starts=src_starts,
                    span_lens=span_lens,
                    cos=cos,
                    sin=sin,
                    fc_w=fc_w,
                    fc_s=fc_s,
                    hidden_norm_w=hidden_norm_w,
                    qkv_w_list=qkv_w,
                    qkv_s_list=qkv_s,
                    k_norm_list=k_norm_w,
                    kv_bufs=kv_init,
                    q_size=q_size,
                    kv_size=kv_size,
                    head_dim=head_dim,
                    rms_eps=rms_eps,
                )
                written = sorted(
                    int(d) + o
                    for d, n in zip(dst_starts, span_lens, strict=True)
                    for o in range(int(n))
                )
                for layer in range(num_layers):
                    got = np.asarray(got_bufs[layer]).reshape(
                        -1, 1, kv_packing, head_dim
                    )
                    ref = ref_bufs[layer].reshape(-1, 1, kv_packing, head_dim)
                    init = np.asarray(kv_init[layer]).reshape(
                        -1, 1, kv_packing, head_dim
                    )
                    untouched = [
                        s for s in range(num_pages * page_size) if s not in written
                    ]
                    np.testing.assert_array_equal(
                        got[untouched].view(np.uint8), init[untouched].view(np.uint8)
                    )
                    got_w = got[written].astype(np.float32)
                    ref_w = ref[written].astype(np.float32)
                    if kv_dtype == jnp.float8_e4m3fn:
                        np.testing.assert_allclose(got_w, ref_w, rtol=0.13, atol=2e-2)
                    else:
                        np.testing.assert_allclose(got_w, ref_w, rtol=1e-2, atol=2e-2)
                np.testing.assert_array_equal(
                    np.asarray(got_tail, dtype=np.float32), ref_tail
                )


if __name__ == "__main__":
    unittest.main()
