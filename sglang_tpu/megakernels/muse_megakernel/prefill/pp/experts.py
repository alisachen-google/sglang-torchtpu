# SPDX-License-Identifier: Apache-2.0
"""The PP stage's routed experts: the (row, slot) pairs sorted by expert into one grouped gemm
over all 256 local experts per projection.

fp4 layers (block-256 bf16 scales): w13 over the expert-sorted packed rows in two segments (the
first segment's gemm runs under the gather of the rest), then w2 scatters each output row
straight to its slot-major row, and one Pallas pass applies the post-expert norm, the routing
weights and the e4m3 quantization for the unpool. fp8 layers (0 and 61, per-channel scales):
stock gmm_v2 calls and a gather to slot-major order.
"""

from __future__ import annotations

import dataclasses
import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.megakernels.muse_megakernel.prefill.pp import gmm as PG
from sglang_tpu.megakernels.muse_megakernel.prefill.pp.kernels import (
    BF16,
    N_EXPERTS,
    TOP_K,
    _cp_pack,
    _wsum_pallas,
    _xe_pack_pallas,
)
from sglang_tpu.moe.pallas import gmm_v2 as G
from sglang_tpu.moe.pallas.gmm_v2 import TileSizes, gmm_v2

# fp4 expert tiles (tile_m, tile_k, tile_n, row_level): spep's fp4 tiles; w2 one 4096 n tile
FP4_W13_TILES = (320, 4096, 2048, 80)
FP4_W2_TILES = (320, 4096, 4096, 80)
# fp8 expert tiles (prefill/spep EXPERT_TILES fp8; w13 tile_n halved like its fused silu)
FP8_W13_TILES, FP8_W2_TILES = (256, 4096, 2048, 64), (256, 4096, 4096, 64)
# xe pack blocks (rblk, sub, grp, unroll)
XE_PACK = (512, 16, 32, 8)
# w13 rows of the first segment: its gemm runs under the gather of the rest
W13_SPLIT_ROWS = 4096
# _w2_rp row buffers: a tile's row DMAs get nbuf - 1 steps
W2_NBUF = 3
# post-expert wsum on the w2 column pairs (rsub, rblk, unroll)
WSUM_CP = (16, 256, 8)
# fp8 layers' wsum rows per block
WSUM_RBLK = 256


def _sort(ids):
    n = ids.shape[0]
    flat = ids.reshape(n * TOP_K)
    order = jnp.argsort(flat, stable=True)
    counts = jnp.zeros((N_EXPERTS,), jnp.int32).at[flat].add(1)
    return order, counts


def moe_fp4(ids, tw, xe, pre, post, w13, s13, w2, s2):
    """-> (e4m3 u [n, He], f32 [n, 1] scales) for the unpool. ids / tw [n, K]; xe [n, He]
    before the pre-expert norm; w13 / w2 u32 words of e2m1 codes along K, scales
    bf16 [E, K / 256, N]."""
    n = ids.shape[0]
    he = xe.shape[1]
    with jax.named_scope("pp_moe_sort"):
        order, counts = _sort(ids)
        xp = _xe_pack_pallas(xe, pre, *XE_PACK)
        src = order // TOP_K
        m0 = W13_SPLIT_ROWS
        lhs = (xp[src[:m0]], xp[src[m0:]])
        # Expert-sorted row m -> slot-major row (k, t) of y3. A tile
        # may read ahead in this table, even for a suppressed transfer.
        slot_row = jnp.concatenate(
            [
                (order % TOP_K) * n + order // TOP_K,
                jnp.zeros((FP4_W2_TILES[0],), jnp.int32),
            ]
        )
    with jax.named_scope("pp_gmm_w13"):
        m = n * TOP_K
        cum = jnp.cumsum(counts)
        ca = jnp.clip(cum, 0, m0) - jnp.clip(cum - counts, 0, m0)
        h = None
        for x, c, off in ((lhs[0], ca, 0), (lhs[1], counts - ca, m0)):
            h = PG.gmm_pp(
                x,
                w13,
                c,
                s13,
                zero_initialize=False,
                preferred_element_type=BF16,
                rhs_quant_dtype=jnp.float4_e2m1fn,
                maybe_quantize_lhs=True,
                lhs_scale_per_row=True,
                fuse_act="silu",
                lhs_packed_rows=True,
                tile_info=PG.PPTiles(*FP4_W13_TILES, out_off=off, out_m=m),
                out_prev=h,
            )
    with jax.named_scope("pp_gmm_w2"):
        y = _w2_rp(h, counts, w2, s2, TileSizes(*FP4_W2_TILES), slot_row)
    with jax.named_scope("pp_wsum"):
        rsub, rblk, unroll = WSUM_CP
        return _wsum_pallas(
            y.reshape(TOP_K, n, he // 2),
            tw,
            post,
            rsub=rsub,
            rblk=rblk,
            tw_rows=True,
            unroll=unroll,
            cp=TOP_K,
        )


def moe_fp8(ids, tw, xe, pre, post, w13, s13, w2, s2):
    """moe_fp4 for e4m3 experts (u32 words of 4 codes along K, scales bf16 [E, 2, 1, N])."""
    n = ids.shape[0]
    he = xe.shape[1]
    with jax.named_scope("pp_moe_sort"):
        order, counts = _sort(ids)
        lhs = _xe_pack_pallas(xe, pre, *XE_PACK)[order // TOP_K]

    def gmm(x, w, s, act, tiles, packed):
        return gmm_v2(
            lhs=x,
            rhs=w,
            group_sizes=counts,
            rhs_scale=s,
            zero_initialize=False,
            preferred_element_type=BF16,
            rhs_quant_dtype=jnp.float8_e4m3fn,
            maybe_quantize_lhs=True,
            lhs_scale_per_row=True,
            fuse_act=act,
            tile_info=TileSizes(*tiles),
            lhs_packed_rows=packed,
        )

    with jax.named_scope("pp_gmm_w13"):
        h = gmm(lhs, w13, s13, "silu", FP8_W13_TILES, True)
    with jax.named_scope("pp_gmm_w2"):
        y = gmm(h, w2, s2, None, FP8_W2_TILES, False)
    with jax.named_scope("pp_wsum"):
        inv = jnp.argsort(order)
        y3 = y[inv.reshape(n, TOP_K).T.reshape(-1)].reshape(TOP_K, n, he)
        return _wsum_pallas(y3, tw, post, rblk=WSUM_RBLK)


def _w2_wait_widths(tile_rows: int, total_rows: int) -> tuple[int, ...]:
    """Static copy widths for draining any live row count in one tile."""
    return tuple(1 << i for i in range(min(tile_rows, total_rows).bit_length()))


def _w2_packed_row(j, tm: int):
    """Row of the even/odd column-pair buffer for a logical tile row."""
    return (j & 1) * (tm // 2) + (j >> 1)


def _w2_rp(h, counts, w2, s2, tiles, slot_row):
    """The w2 gemm (gmm_v2's quantized row-scale body per 256-column chunk: same ops in the
    same order, bit-exact) with each bf16 output row repacked to u32 column pairs (word
    128 g + l = bf16 bits of y[256 g + l] | y[256 g + 128 + l] << 16) and DMAed to row
    slot_row[m] of u32 [M, N / 2]. Issue only rows owned by the current expert.
    Tile i's row DMAs are issued during tile i + 1's matmul."""
    go = jnp.array([0], jnp.int32)
    vmem = G.default_vmem_limit_bytes()
    cfgs = G.make_gmm_configs(
        h,
        w2,
        s2,
        None,
        counts,
        go,
        tile_info=tiles,
        vmem_limit_bytes=vmem,
        out_dtype=BF16,
        acc_dtype=None,
        maybe_quantize_lhs=True,
        zero_initialize=False,
        rhs_quant_dtype=jnp.float4_e2m1fn,
        lhs_scale_per_row=True,
    )
    dims, t = cfgs.dims, cfgs.tiles
    lc, rc = cfgs.lhs_cfgs, cfgs.rhs_cfgs
    sub, tm, tk, tn = dims.size_lhs_sublane, t.tile_m, t.tile_k, t.tile_n
    M, N = dims.size_m, dims.size_n
    assert sub == 16 and tk == dims.size_k and tn == N and lc.row_scale and rc.has_scale
    assert not rc.has_bias and not lc.lhs_is_quantized and cfgs.fuse_act is None
    assert (
        not rc.dequantize_in_vmem
        and not rc.requantize_in_vmem
        and rc.scale_block_n == 1
    )
    mxu = pltpu.get_tpu_info().mxu_column_size
    assert mxu == 256, mxu
    qbs = rc.quant_block_size
    acc_dt = cfgs.acc_dtype
    sc_dt = jnp.float32 if G._FP32_MOE_SCALES else acc_dt
    q_dt = lc.quant_dtype
    nch = tn // mxu
    nbuf = W2_NBUF
    W = N // 2
    assert slot_row.shape == (M + tm,), slot_row.shape
    assert nbuf >= 2 and tm % 2 == 0
    per = -(-tm // nch)  # row DMAs issued per column chunk
    level = t.row_level
    sizes = list(range(level, tm, level)) + [tm] if level else [tm]
    widths = _w2_wait_widths(tm, M)

    def drain(md, obuf, y_hbm, sem, slot, tile):
        # DMA semaphores track bytes. One start per live row contributes W
        # words. Use static wait sizes whose sum is exactly that row count.
        count = md.gm_id_to_m_offset[tile + 1] - md.gm_id_to_m_offset[tile]
        for width in widths:

            @pl.when((count & width) != 0)
            def _wait(width=width):
                pltpu.make_async_copy(
                    obuf.at[slot, pl.ds(0, width)],
                    y_hbm.at[pl.ds(0, width)],
                    sem.at[slot],
                ).wait()

    def body(lhs_t, rhs_t, *refs):
        partial, md, slot_ref, y_hbm, obuf, sem, stg = refs
        del partial, stg
        gm = pl.program_id(1)
        me_l = md.gm_id_to_m_offset[gm + 1] - md.gm_row_start[gm] * sub
        # gm >= 0, so a truncating remainder equals %
        slot = lax.rem(gm, nbuf)
        ps = lax.rem(gm + nbuf - 1, nbuf)
        gp = jnp.maximum(gm - 1, 0)
        p_start = md.gm_id_to_m_offset[gp]
        p_end = md.gm_id_to_m_offset[gp + 1]
        p_off = md.gm_row_start[gp] * sub
        p_lo = jnp.where(gm == 0, tm, p_start - p_off)
        p_hi = jnp.where(gm == 0, 0, p_end - p_off)

        @pl.when(gm >= nbuf)
        def _reuse():
            # The initial step has no outgoing tile. Wait only on wrap.
            drain(md, obuf, y_hbm, sem, slot, jnp.maximum(gm - nbuf, 0))

        def issue(j):
            # Statically interleave row writes with the matmul as before.
            # Keep the padded SMEM lookup outside the conditional so there
            # is no indirect memory access inside the DMA predicate.
            dst = slot_ref[p_off + j]
            vr = _w2_packed_row(j, tm)

            @pl.when(jnp.logical_and(p_lo <= j, j < p_hi))
            def _send():
                pltpu.make_async_copy(
                    obuf.at[ps, pl.ds(vr, 1)], y_hbm.at[pl.ds(dst, 1)], sem.at[ps]
                ).start()

        def mm(rows):
            n_sub = rows // sub
            x = lhs_t[:n_sub].reshape(-1, tk)
            dmax = float(jnp.finfo(q_dt).max)
            row_s = jnp.max(jnp.abs(x), axis=1, keepdims=True) / dmax
            row_s_inv = jnp.where(row_s == 0, 0, 1 / row_s)
            lhs_q = (x * row_s_inv).astype(q_dt)
            for c in range(nch):
                c0 = c * mxu
                # before this chunk's obuf stores: the DMAs overlap its matmul
                for j in range(c * per, min(tm, (c + 1) * per)):
                    issue(j)
                rhs = pltpu.bitcast(rhs_t.weight[:, c0 : c0 + mxu], rc.quant_dtype)
                acc_n = jnp.zeros((rows, mxu), acc_dt)
                for k0 in range(0, tk, qbs):
                    blk = jnp.matmul(
                        lhs_q[:, k0 : k0 + qbs],
                        rhs[k0 : k0 + qbs, :],
                        preferred_element_type=jnp.float32,
                    ).astype(acc_dt)
                    rs = G._block_scale(rhs_t.scale, k0 // qbs)[..., c0 : c0 + mxu]
                    tb = (blk.astype(sc_dt) * rs.astype(sc_dt)).astype(acc_dt)
                    acc_n = acc_n + tb
                acc_n = (acc_n.astype(sc_dt) * row_s.astype(sc_dt)).astype(acc_dt)
                w0 = c * 128
                even, odd = _cp_pack(acc_n.astype(BF16))
                obuf[slot, pl.ds(0, rows // 2), w0 : w0 + 128] = even
                obuf[slot, pl.ds(tm // 2, rows // 2), w0 : w0 + 128] = odd

        for i, r in enumerate(sizes):
            lo = sizes[i - 1] if i else 0
            cond = (
                me_l > lo if r == sizes[-1] else jnp.logical_and(me_l > lo, me_l <= r)
            )
            pl.when(cond)(functools.partial(mm, r))

    def kernel(gs_ref, go_ref, *refs):
        slot_ref, lhs_ref, rhs_ref, y_hbm, partial, md, obuf, sem, stg = refs
        rhs_ref = dataclasses.replace(
            rhs_ref, weight=rhs_ref.weight.bitcast(jnp.uint32)
        )
        num_gm = PG.fill_metadata(gs_ref, go_ref, md, cfgs=cfgs)
        in_specs, _ = PG.generate_block_specs(md, cfgs)
        lhs_in = lhs_ref.reshape(-1, sub, lhs_ref.shape[-1])
        pipe = pltpu.emit_pipeline(body, grid=(1, num_gm, 1), in_specs=in_specs)
        pipe(
            lhs_in,
            rhs_ref,
            scratches=[partial, md, slot_ref, y_hbm, obuf, sem, stg],
        )
        # the last tile's rows, then wait for the last nbuf tiles' DMAs
        g = num_gm - 1
        s = g % nbuf
        p_start = md.gm_id_to_m_offset[g]
        p_end = md.gm_id_to_m_offset[g + 1]
        p_off = md.gm_row_start[g] * sub

        def last(j, c):
            dst = slot_ref[p_off + j]
            vr = _w2_packed_row(j, tm)
            pltpu.make_async_copy(
                obuf.at[s, pl.ds(vr, 1)], y_hbm.at[pl.ds(dst, 1)], sem.at[s]
            ).start()
            return c

        lax.fori_loop(p_start - p_off, p_end - p_off, last, 0)
        for age in range(nbuf):

            @pl.when(g >= age)
            def _flush(age=age):
                tile = jnp.maximum(g - age, 0)
                drain(md, obuf, y_hbm, sem, tile % nbuf, tile)

    max_num_gm = dims.size_group + pl.cdiv(M, tm) - 1
    md_shape = PG.MetadataRef(
        gm_id_to_group_id=pltpu.SMEM((max_num_gm,), jnp.int32),
        gm_id_to_m_offset=pltpu.SMEM((max_num_gm + 1,), jnp.int32),
        gm_row_start=pltpu.SMEM((max_num_gm,), jnp.int32),
        gm_lhs_rows=pltpu.SMEM((max_num_gm,), jnp.int32),
        gm_out_rows=pltpu.SMEM((max_num_gm,), jnp.int32),
    )
    scratch = [
        pltpu.VMEM((sub, tn), BF16),
        md_shape,
        pltpu.VMEM((nbuf, tm, W), jnp.uint32),
        pltpu.SemaphoreType.DMA((nbuf,)),
        pltpu.VMEM((tm, mxu), BF16),
    ]
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    in_specs = [hbm, G.WeightsRef(weight=hbm, scale=hbm, bias=None)]
    ops = (counts, go, slot_row, h, G.WeightsRef(weight=w2, scale=s2, bias=None))
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((M, W), jnp.uint32),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            in_specs=in_specs,
            out_specs=pl.BlockSpec(memory_space=pl.ANY),
            scratch_shapes=scratch,
        ),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=vmem, disable_bounds_checks=True
        ),
        name="gmm_v2-w2rp-sc-gm2",
    )(*ops)
