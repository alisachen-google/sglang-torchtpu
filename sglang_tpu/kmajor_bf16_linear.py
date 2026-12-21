# SPDX-License-Identifier: Apache-2.0
"""K-major bf16 copies of a draft's linears, for the fused DFlash draft kernels.

The kernels stream a projection K-major (``[K, N]``, contraction rows first). With fp8
weight-only linears (``fp8_weight_linear.py``) they read ``fp8_w8k`` and ``fp8_scale``.
A draft served at the precision it ships in keeps its bf16 weights: this module adds
the same layout in bf16, ``kmajor_w`` with a ``kmajor_scale`` of ones, next to the
weight. The layer's forward is untouched, so every call outside the fused kernels
still runs ``F.linear`` on ``weight``.
"""

import torch

from sglang.srt.layers.linear import LinearBase
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

KMAJOR_WEIGHT = "kmajor_w"
KMAJOR_SCALE = "kmajor_scale"
# Output columns are padded to a tile, as quantize_k_major pads the fp8 copy.
_TILES = (512, 256, 128)


def _padded_columns(n: int) -> int:
    tile = next((t for t in _TILES if n % t == 0), _TILES[0])
    return -(-n // tile) * tile


def kmajor_bf16(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """torch ``[N, K]`` -> bf16 K-major ``[K, Np]`` and f32 ``[1, Np]`` of ones.

    The values are the weight's own, cast to bf16 (exact for a bf16 weight); padded
    columns are zero with scale 0. Built on the host and uploaded: a tensor built in
    place on the device is re-materialized by an eager program every step.
    """
    n, k = weight.shape
    padded = _padded_columns(n)
    host = weight.detach().to(device="cpu", dtype=torch.bfloat16)
    wk = torch.zeros((k, padded), dtype=torch.bfloat16)
    wk[:, :n] = host.t()
    scale = torch.zeros((1, padded), dtype=torch.float32)
    scale[:, :n] = 1.0
    return wk.to(weight.device), scale.to(weight.device)


def _attach(layer: torch.nn.Module) -> None:
    wk, scale = kmajor_bf16(layer.weight)
    # Buffers on the layer, so the direct tracer lifts them as graph inputs.
    layer.register_buffer(KMAJOR_WEIGHT, wk, persistent=False)
    layer.register_buffer(KMAJOR_SCALE, scale, persistent=False)


def install_kmajor_bf16_linears(
    module: torch.nn.Module, plain_names: tuple[str, ...] = ()
) -> int:
    """Give every unquantized sglang linear under ``module``, and every plain
    ``nn.Linear`` child named in ``plain_names``, a K-major bf16 copy; returns the count."""
    count = 0
    for sub in module.modules():
        if isinstance(sub, LinearBase) and isinstance(
            sub.quant_method, UnquantizedLinearMethod
        ):
            _attach(sub)
            count += 1
    for parent in module.modules():
        for name, child in parent.named_children():
            if name in plain_names and type(child) is torch.nn.Linear:
                _attach(child)
                count += 1
    return count


def kernel_weight(layer: torch.nn.Module) -> torch.Tensor | None:
    """The K-major weight a fused kernel streams for ``layer``: the fp8 weight-only
    copy when the layer has one, else the bf16 copy, else None."""
    buffers = layer._buffers
    fp8 = buffers.get("fp8_w8k")
    return fp8 if fp8 is not None else buffers.get(KMAJOR_WEIGHT)


def kernel_scale(layer: torch.nn.Module) -> torch.Tensor | None:
    """The per-column scale that goes with ``kernel_weight``."""
    buffers = layer._buffers
    if buffers.get("fp8_w8k") is not None:
        return buffers.get("fp8_scale")
    return buffers.get(KMAJOR_SCALE)
