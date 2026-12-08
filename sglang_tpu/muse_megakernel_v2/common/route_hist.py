# SPDX-License-Identifier: Apache-2.0
"""Routing histogram dump of the prefill program (SGLANG_TPU_MUSE_ROUTE_HIST).

SGLANG_TPU_MUSE_ROUTE_HIST=<N> (default 0: off, nothing is traced or computed): the prefill
program appends one block of columns to its aux output holding, per layer, how many (row,
slot) pairs of the batch's LIVE rows the router sent to each expert, and the host logs it every
N batches as one ``ROUTEHIST`` line per layer. Counts sum to live rows x top_k per layer.

The model forward is traced by torch.compile, so the two halves live apart: split() runs in the
trace (static slices and one attribute store), flush() runs on the host after the compiled
forward returned (compilation/compiled_forward_shim.py) and does everything that depends on
values: the every-N decision, the rank test, the read-back and the logging.

The block rides the aux output (bf16): each count is three base-128 digits, exact in bf16.
"""

import logging
import os

logger = logging.getLogger(__name__)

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


class _Sink:
    """Where the traced forward leaves the batch's block for the host side (one prefill model
    per process)."""

    blk = None


SINK = _Sink()
# host side: the last block flushed and how many batches were seen
_seen = [None, 0]


def split(aux, n_layers: int, n_experts: int):
    """TRACED (the model forward runs under torch.compile): static slices only. Leaves the
    block in SINK (an attribute store Dynamo replays after the graph) and returns aux without
    it. Nothing here may depend on tensor values or on a Python counter."""
    w = cols(aux.shape[0], n_layers, n_experts)
    SINK.blk = aux[:, aux.shape[1] - w :]
    return aux[:, : aux.shape[1] - w]


def flush(*, rank: int, n_layers: int, n_experts: int, top_k: int):
    """HOST side, outside any trace, once per forward: on rank 0, for the first batch and
    every EVERY-th after, reads the block back and logs one ROUTEHIST line per layer. Returns
    (batch number, counts) when it logged, else None. Other ranks and other batches cost one
    identity test (no read-back)."""
    blk = SINK.blk
    if blk is None or blk is _seen[0]:
        return None
    _seen[0] = blk
    _seen[1] += 1
    n = _seen[1]
    if rank != 0 or not (n == 1 or n % EVERY == 0):
        return None
    counts = decode(blk, n_layers, n_experts)
    for layer, row in enumerate(counts):
        total = sum(row)
        logger.info(
            "ROUTEHIST batch=%d rows=%d live=%d top_k=%d layer=%d sum=%d counts=%s",
            n,
            blk.shape[0],
            total // top_k,
            top_k,
            layer,
            total,
            ",".join(map(str, row)),
        )
    return n, counts


def flush_model(model):
    """flush() for a served model (host side; a model without the SP + TP megakernel prefill
    is left alone)."""
    mk = getattr(model, "_megakernel", None)
    if mk is None or not getattr(mk, "prefill_sptp", False):
        return None
    g = mk.geo
    return flush(
        rank=mk.tp_rank, n_layers=g.n_layers, n_experts=g.n_experts, top_k=g.top_k
    )


def decode(blk, n_layers: int, n_experts: int):
    """Host side: the block (torch [rows, cols]) -> counts, a list of n_layers lists."""
    flat = blk.float().reshape(-1)[: n_layers * n_experts * 3].cpu().round().long()
    v = flat.reshape(n_layers, n_experts, 3)
    return (v[:, :, 0] + _BASE * v[:, :, 1] + _BASE * _BASE * v[:, :, 2]).tolist()
