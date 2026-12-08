# SPDX-License-Identifier: Apache-2.0
"""Routing histogram dump of the prefill program (SGLANG_TPU_MUSE_ROUTE_HIST).

SGLANG_TPU_MUSE_ROUTE_HIST=<N> (default 0: off, nothing is traced or computed): the prefill
program appends one block of columns to its aux output holding, per layer, how many (row,
slot) pairs of the batch's LIVE rows the router sent to each expert, and the host logs it every
N batches as one ``ROUTEHIST`` line per layer. Counts sum to live rows x top_k per layer.

The block rides the aux output (bf16): each count is three base-128 digits, exact in bf16.
"""

import os

EVERY = int(os.environ.get("SGLANG_TPU_MUSE_ROUTE_HIST", "0") or 0)
ON = EVERY > 0
_LANE = 128
_BASE = 128


def cols(rows: int, n_layers: int, n_experts: int) -> int:
    """Width of the block appended to aux [rows, ...]: whole 128-lane columns."""
    if not ON:
        return 0
    need = n_layers * n_experts * 3
    return _LANE * -(-need // (rows * _LANE))


def own_counts(ids_own, me, n_live, *, rows_per_rank: int, n_experts: int, top_k: int):
    """[n_experts] int32: pairs of this rank's live rows per expert (ids_own [Ts, >= top_k])."""
    import jax.numpy as jnp

    ids2 = ids_own.reshape(rows_per_rank, -1)[:, :top_k]
    row = me * rows_per_rank + jnp.arange(rows_per_rank, dtype=jnp.int32)
    ok = (row < n_live)[:, None] & (ids2 >= 0) & (ids2 < n_experts)
    hit = (ids2[:, :, None] == jnp.arange(n_experts, dtype=ids2.dtype)[None, None, :]) & ok[
        :, :, None
    ]
    return jnp.sum(hit.astype(jnp.int32), axis=(0, 1))


def block(hists, *, rows: int, n_experts: int):
    """The aux block [rows, cols] bf16 of per-layer counts hists (list of [n_experts] int32)."""
    import jax.numpy as jnp

    h = jnp.stack(hists)  # [L, E]
    d = jnp.stack([h % _BASE, (h // _BASE) % _BASE, h // (_BASE * _BASE)], axis=-1)
    flat = d.reshape(-1).astype(jnp.bfloat16)
    w = cols(rows, len(hists), n_experts)
    return jnp.pad(flat, (0, rows * w - flat.shape[0])).reshape(rows, w)


def decode(blk, n_layers: int, n_experts: int):
    """Host side: the block (torch [rows, cols]) -> counts, a list of n_layers lists."""
    flat = blk.float().reshape(-1)[: n_layers * n_experts * 3].cpu().round().long()
    v = flat.reshape(n_layers, n_experts, 3)
    return (v[:, :, 0] + _BASE * v[:, :, 1] + _BASE * _BASE * v[:, :, 2]).tolist()
