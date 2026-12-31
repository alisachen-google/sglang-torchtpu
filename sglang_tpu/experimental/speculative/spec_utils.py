"""Host-side helpers shared by every TpuSpecWorker algorithm."""

from __future__ import annotations

import contextlib
import logging
from collections import deque
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

import torch

from sglang.srt.utils.device import is_pin_memory_available

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch


def prompt_positions(*, prefix_lens: list[int], extend_lens: list[int]) -> torch.Tensor:
    """CPU [sum(extend_lens)] positions prefix_len .. prefix_len + extend_len - 1 per request."""
    assert len(prefix_lens) == len(extend_lens), (len(prefix_lens), len(extend_lens))
    extend = torch.tensor(extend_lens, dtype=torch.int64)
    starts = torch.repeat_interleave(
        torch.tensor(prefix_lens, dtype=torch.int64), extend
    )
    row_starts = torch.repeat_interleave(torch.cumsum(extend, 0) - extend, extend)
    return starts + torch.arange(int(extend.sum())) - row_starts


def pad_rows(tensor: torch.Tensor, rows: int) -> torch.Tensor:
    """Zero-pad dim 0 up to rows (a compile bucket); identity when already there."""
    pad = rows - tensor.shape[0]
    assert pad >= 0, (tensor.shape, rows)
    if pad == 0:
        return tensor
    return torch.nn.functional.pad(tensor, [0, 0] * (tensor.dim() - 1) + [0, pad])


# On TPU, is_pin_memory_available("tpu") is False, so the local `padded` CPU
# staging tensor allocated in padded_h2d() (e.g. verify_plan [pbs, 9] int64 on
# every decode step) is pageable (padded.is_pinned() == False).
# Keeping recent unpinned `padded` buffers alive in this 64-entry ring (~140 KB,
# >30 steps / ~300 ms vs ~0.13 ms H2D DMA) prevents Python from freeing/reusing
# the host memory before the async DMA completes (the TorchTPU 0.3.0 UAF from
# #2438), without falling back to blocking H2D (which drains the entire queued
# TPU stream on torch_tpu and collapses step-to-step overlap).
_H2D_KEEPALIVE: deque[torch.Tensor] = deque(maxlen=64)


def padded_h2d(rows_cpu: torch.Tensor, rows: int, device: str) -> torch.Tensor:
    """Zero-pad host rows to a batch bucket and upload asynchronously."""
    padded = torch.zeros(
        (rows, *rows_cpu.shape[1:]),
        dtype=rows_cpu.dtype,
        pin_memory=is_pin_memory_available(device),
    )
    padded[: rows_cpu.shape[0]] = rows_cpu
    if not padded.is_pinned():
        _H2D_KEEPALIVE.append(padded)
    return padded.to(device, non_blocking=True)


class BlockVerifyPlanCache:
    """Reuse the current block worker's device plan across contiguous KV writes.

    For a map of consecutive slots, slot(base + i) - base is independent
    of the committed length until the mapping changes. Encode all maps of
    that plan as offsets with a negative base. The block selector rebases
    them at the *device* length. Never extrapolate past a page boundary:
    every candidate of every live map is checked against the current host
    window before reusing a plan. A discontinuity keeps the original plan.
    """

    def __init__(self) -> None:
        self._logged_reuse = False
        self._key = None
        self._offsets: torch.Tensor | None = None
        self._device_plan: torch.Tensor | None = None

    def upload(
        self, plan: torch.Tensor, maps: int, padded_bs: int, device: str
    ) -> torch.Tensor:
        assert plan.device.type == "cpu"
        width = plan.shape[1] - 1
        if maps < 1 or not width or width % maps or plan.dtype != torch.int64:
            return padded_h2d(plan, padded_bs, device)
        key = (device, padded_bs, maps)
        offsets = plan[:, :-1] - plan[:, -1:]
        if (
            self._key == key
            and self._offsets is not None
            and torch.equal(offsets, self._offsets)
        ):
            assert self._device_plan is not None
            if not self._logged_reuse:
                logging.getLogger(__name__).info(
                    "Reusing a block verify plan on device (maps=%d, bucket=%d)",
                    maps,
                    padded_bs,
                )
                self._logged_reuse = True
            return self._device_plan

        rows = offsets.view(len(plan), maps, width // maps)
        if not torch.equal(rows[:, :, 1:], rows[:, :, :-1] + 1):
            return padded_h2d(plan, padded_bs, device)
        encoded = torch.cat((offsets, torch.full_like(plan[:, -1:], -1)), dim=1)
        uploaded = padded_h2d(encoded, padded_bs, device)
        self._key, self._offsets, self._device_plan = key, offsets, uploaded
        return uploaded


@contextlib.contextmanager
def overridden_fields(
    batch: ScheduleBatch, **overrides: Any
) -> Iterator[ScheduleBatch]:
    """batch with overrides set, restored on exit."""
    live = {name: getattr(batch, name) for name in overrides}
    for name, value in overrides.items():
        setattr(batch, name, value)
    try:
        yield batch
    finally:
        for name, value in live.items():
            setattr(batch, name, value)
