# SPDX-License-Identifier: Apache-2.0
"""Token-major DFlash K/V packing shared by the Pallas and reference writers."""

import torch


def interleave_kv(k, v, packed, packing, *, xp):
    """Interleave K and V, preserving any per-head padding of the destination.

    The ordinary FP8 layout has ceil(heads / 2) words. A PP draft producer
    can allocate one word per head to match the single-head decoder. Use
    static shapes so the Pallas write needs no additional HBM operands.
    """
    tokens, heads, dim = k.shape
    if packing == 4 and packed == heads and heads > 1:
        zero = xp.zeros_like(k)
        return xp.stack([k, v, zero, zero], 2).reshape(tokens, 4 * heads, dim)
    return xp.stack([k, v], 2).reshape(tokens, 2 * heads, dim)


def scatter_kv_ref(
    buf: torch.Tensor, loc: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> None:
    """Reference write of already rotated keys and the corresponding values."""
    packed, packing, padded_dim = buf.shape[2:]
    kv = interleave_kv(k, v, packed, packing, xp=torch)
    kv = torch.nn.functional.pad(
        kv, (0, padded_dim - k.shape[2], 0, packed * packing - kv.shape[1])
    )
    rows = kv.reshape(k.shape[0], packed, packing, padded_dim).to(buf.dtype)
    dst = buf.flatten(0, 1)
    if buf.device.type == "cpu" and buf.dtype == torch.float8_e4m3fn:
        # PyTorch has no FP8 index_copy_cpu. Cast first, then scatter raw bytes.
        dst, rows = dst.view(torch.uint8), rows.view(torch.uint8)
    dst.index_copy_(0, loc, rows)
