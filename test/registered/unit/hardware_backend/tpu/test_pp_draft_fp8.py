# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for single-head FP8 DFlash destination pages."""

from types import SimpleNamespace

import pytest
import torch
from sglang.srt import runtime_context
from sglang.test.ci.ci_register import register_cpu_ci

from sglang_tpu.disaggregation.raiden.pool_spans import part_spans, splits_head_packs
from sglang_tpu.hooks.draft_kv_pool import (
    draft_cell_size_per_token,
    draft_mha_pool_class,
)
from sglang_tpu.kv_pool import TpuFusedMHATokenToKVPool, TpuPPDraftFP8KVPool

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

FP8 = torch.float8_e4m3fn
DST_TP = "SGLANG_RAIDEN_DRAFT_DST_TP"
BACKEND = "pallas_tpu_rpa_v3"


def _pool(cls, heads, dtype=FP8):
    return cls(
        size=512,
        page_size=256,
        dtype=dtype,
        head_num=heads,
        head_dim=128,
        layer_num=2,
        device="cpu",
        enable_memory_saver=False,
    )


def test_one_head_bytes_and_logical_views(monkeypatch):
    """Compare all producer words to independently rotated single-head rows."""
    pytest.importorskip("jax")
    from sglang_tpu.dflash_draft_kv_write import _scatter_layer_kv
    from sglang_tpu.kv_fused_rope_write import fused_rope_write_kv_ref

    monkeypatch.setenv(DST_TP, "8")
    producer = _pool(TpuPPDraftFP8KVPool, 8)
    compact = _pool(TpuFusedMHATokenToKVPool, 8)
    decoder = _pool(TpuFusedMHATokenToKVPool, 1)
    assert producer.kv_cache_layout != compact.kv_cache_layout
    assert producer.kv_buffer[0].nbytes == 8 * decoder.kv_buffer[0].nbytes
    assert producer.kv_buffer[0].nbytes == 2 * compact.kv_buffer[0].nbytes
    loc = torch.tensor([256, 257, 511, 512, 541, 550])
    gen = torch.Generator().manual_seed(204)
    k, v = torch.randn(2, 2, len(loc), 8, 128, dtype=torch.bfloat16, generator=gen)
    cos = torch.zeros(len(loc), 64, dtype=k.dtype)
    sin = torch.ones_like(cos)
    want_k = torch.cat([-k[..., 64:], k[..., :64]], -1)
    for pool in (producer, compact):
        for buf in pool.kv_buffer:
            buf.view(torch.uint8).fill_(19)
        fused_rope_write_kv_ref(
            loc=loc, k=k, v=v, cos=cos, sin=sin, kv_bufs=pool.kv_buffer
        )
        for layer, buf in enumerate(pool.kv_buffer):
            raw = buf.flatten(0, 1).view(torch.uint8)
            assert (raw[258] == 19).all()
            for logical, expected in zip(
                pool.get_kv_buffer(layer), (want_k[layer], v[layer])
            ):
                assert torch.equal(
                    logical.view(torch.uint8)[loc], expected.to(FP8).view(torch.uint8)
                )
            if pool is producer:
                assert not raw[loc, :, 2:].any()
                for rank in range(8):
                    _scatter_layer_kv(
                        kv_pool=decoder,
                        layer_idx=layer,
                        loc=loc,
                        k=want_k[layer, :, rank : rank + 1],
                        v=v[layer, :, rank : rank + 1],
                    )
                    native = (
                        decoder.kv_buffer[layer].flatten(0, 1).view(torch.uint8)[loc]
                    )
                    assert torch.equal(raw[loc, rank : rank + 1], native)


def test_jax_writer_shapes():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    import numpy as np

    from sglang_tpu.kv_fused_rope_write import fused_rope_write_kv_jax
    from sglang_tpu.kv_head_packing import interleave_kv

    keys = np.arange(4 * 8 * 128, dtype=np.float32).reshape(4, 8, 128)
    actual = jax.jit(lambda k: interleave_kv(k, -k, 8, 4, xp=jnp))(keys)
    expected = np.zeros((4, 8, 4, 128), dtype=keys.dtype)
    expected[:, :, 0] = keys
    expected[:, :, 1] = -keys
    np.testing.assert_array_equal(actual, expected.reshape(4, 32, 128))

    # Trace the actual Pallas body without requiring a TPU.
    span = jax.ShapeDtypeStruct((8,), jnp.int32)
    kv = jax.ShapeDtypeStruct((2, 256, 8, 128), jnp.bfloat16)
    trig = jax.ShapeDtypeStruct((256, 1, 64), jnp.bfloat16)
    page = jax.ShapeDtypeStruct((3, 256, 8, 4, 128), jnp.float8_e4m3fn)
    result = jax.eval_shape(
        lambda *a: fused_rope_write_kv_jax(*a, max_span_len=256),
        span,
        span,
        span,
        kv,
        kv,
        trig,
        trig,
        page,
        page,
    )
    assert list(result) == [page, page]


def test_selection_and_budget(monkeypatch):
    spec = SimpleNamespace(
        speculative_algorithm="DFLASH", speculative_draft_attention_backend=BACKEND
    )
    parallel = SimpleNamespace(pp_size=8, attn_tp_size=1)
    disagg = SimpleNamespace(
        disaggregation_mode="prefill", disaggregation_transfer_backend="tpu-sync"
    )
    runner = SimpleNamespace(
        is_draft_worker=True, speculative_draft_attention_backend=BACKEND
    )
    monkeypatch.setattr(runtime_context, "get_spec", lambda: spec)
    monkeypatch.setattr(runtime_context, "get_parallel", lambda: parallel)
    monkeypatch.setattr(runtime_context, "get_disagg", lambda: disagg)

    def select():
        return draft_mha_pool_class(lambda _: "original", runner)

    monkeypatch.delenv(DST_TP, raising=False)
    assert select() is TpuFusedMHATokenToKVPool
    monkeypatch.setenv(DST_TP, "8")
    assert select() is TpuPPDraftFP8KVPool
    config = SimpleNamespace(
        get_num_kv_heads=lambda tp: 8 // tp, head_dim=128, v_head_dim=128
    )
    assert (
        draft_cell_size_per_token(
            lambda **kw: 4096,
            draft_model_config=config,
            draft_num_layers=2,
            draft_kv_cache_dtype=FP8,
            tp_size=1,
        )
        == 8192
    )
    runner.is_draft_worker = False
    assert select() == "original"
    runner.is_draft_worker = True
    for obj, name, bad in [
        (parallel, "pp_size", 1),
        (parallel, "attn_tp_size", 2),
        (disagg, "disaggregation_mode", "decode"),
        (disagg, "disaggregation_transfer_backend", "other"),
        (spec, "speculative_algorithm", "EAGLE"),
        (runner, "speculative_draft_attention_backend", "pallas_tpu_flash"),
    ]:
        with (
            monkeypatch.context() as m,
            pytest.raises(ValueError, match="destination TP"),
        ):
            m.setattr(obj, name, bad)
            select()
    for flag in (
        "SGLANG_TPU_DFLASH_DRAFT_MEGAKERNEL",
        "SGLANG_TPU_DFLASH_FUSED_KV_WRITER",
    ):
        with (
            monkeypatch.context() as m,
            pytest.raises(ValueError, match="destination TP"),
        ):
            m.setenv(flag, "1")
            select()
    with pytest.raises(ValueError, match="one KV head"):
        _pool(TpuPPDraftFP8KVPool, 4)
    with pytest.raises(ValueError, match="e4m3"):
        _pool(TpuPPDraftFP8KVPool, 8, torch.bfloat16)


def test_only_marked_pages_allow_one_head_per_rank(monkeypatch):
    monkeypatch.setenv(DST_TP, "8")

    def plan(pool, buf, tp=8, src=None):
        return part_spans(
            [pool],
            [buf],
            [],
            [0],
            tp,
            16,
            with_swa=True,
            draft_swa_total_kv_heads=8,
            src_shard=src,
        )

    compact = _pool(TpuFusedMHATokenToKVPool, 8).kv_buffer[0]
    native = {"tag": "draft.swa.l0", "dtype_tag": "float8_e4m3fn"}
    assert splits_head_packs(native, compact, 8, 8)
    with pytest.raises(ValueError, match="Partial FP8"):
        plan(native, compact)
    marked = dict(native, draft_head_padded=True)
    buf = _pool(TpuPPDraftFP8KVPool, 8).kv_buffer[0]
    with pytest.raises(ValueError, match="one destination rank"):
        plan(marked, buf, 1)
    for pool, tensor, tp, src in [
        (marked, compact, 8, None),
        (marked, buf, 4, None),
        (marked, buf, 8, (0, 2)),
        (dict(marked, tag="swa.l0"), buf, 8, None),
        (dict(marked, seq_along_lane=True), buf, 8, None),
        (dict(marked, dtype_tag="bfloat16"), buf, 8, None),
    ]:
        with pytest.raises(ValueError, match="Invalid one-head"):
            plan(pool, tensor, tp, src)
