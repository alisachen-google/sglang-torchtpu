"""Test switch: snapshot and hold the host source of non-blocking uploads.

A non-blocking host-to-device copy on TPU is enqueued behind prior device work
and reads its host buffer when it runs. A source that is a temporary, or that
the caller rewrites in place, can therefore change before the device reads it.

SGLANG_TPU_H2D_KEEP=1     upload a private host snapshot and hold it
SGLANG_TPU_H2D_KEEP=sync  make the upload blocking instead

Only sources up to SGLANG_TPU_H2D_KEEP_MAX_BYTES (4 MiB) are handled, which
covers request metadata and leaves KV payload uploads alone. The last
SGLANG_TPU_H2D_KEEP_COUNT (8192) snapshots are held.
"""

from __future__ import annotations

import collections
import logging
import os

import torch

logger = logging.getLogger(__name__)

_STATE: dict = {}


def _target_device(args: tuple, kwargs: dict) -> torch.device | None:
    """The device a Tensor.to call names, or None when it names none."""
    target = kwargs.get("device")
    if target is None:
        for arg in args:
            if isinstance(arg, (torch.device, str)):
                target = arg
                break
            if isinstance(arg, torch.Tensor):
                target = arg.device
                break
    if target is None:
        return None
    return torch.device(target) if isinstance(target, str) else target


def _target_dtype(args: tuple, kwargs: dict) -> torch.dtype | None:
    dtype = kwargs.get("dtype")
    if dtype is None:
        for arg in args:
            if isinstance(arg, torch.dtype):
                return arg
            if isinstance(arg, torch.Tensor):
                return arg.dtype
    return dtype


def host_snapshot(
    source: torch.Tensor, dtype: torch.dtype | None, max_bytes: int
) -> torch.Tensor | None:
    """A private contiguous host copy of source in dtype; None when too large."""
    if source.numel() * source.element_size() > max_bytes:
        return None
    if dtype is not None and dtype != source.dtype:
        # A dtype change copies; contiguous() below copies only if still needed.
        snapshot = source.to(dtype)
        return snapshot if snapshot.is_contiguous() else snapshot.contiguous()
    return source.contiguous().clone()


def install(mode: str | None = None, log: logging.Logger | None = None) -> bool:
    """Wrap Tensor.to and Tensor.copy_ once per process; True when active."""
    log = logger if log is None else log
    mode = os.environ.get("SGLANG_TPU_H2D_KEEP", "") if mode is None else mode
    if mode not in ("1", "sync"):
        return False
    if _STATE:
        return True
    max_bytes = int(os.environ.get("SGLANG_TPU_H2D_KEEP_MAX_BYTES", str(4 << 20)))
    kept: collections.deque = collections.deque(
        maxlen=int(os.environ.get("SGLANG_TPU_H2D_KEEP_COUNT", "8192"))
    )
    stats = {"to": 0, "copy": 0, "large": 0}
    orig_to = torch.Tensor.to
    orig_copy = torch.Tensor.copy_
    _STATE.update(kept=kept, stats=stats, orig_to=orig_to, orig_copy=orig_copy)

    def _count(name: str) -> None:
        stats[name] += 1
        total = stats["to"] + stats["copy"]
        if name != "large" and (total == 1 or total % 20000 == 0):
            log.info(
                "Spec step diag h2d-keep: mode=%s to=%d copy=%d large=%d held=%d",
                mode,
                stats["to"],
                stats["copy"],
                stats["large"],
                len(kept),
            )

    def to(self, *args, **kwargs):
        if kwargs.get("non_blocking") is not True or self.device.type != "cpu":
            return orig_to(self, *args, **kwargs)
        target = _target_device(args, kwargs)
        if target is None or target.type == "cpu":
            return orig_to(self, *args, **kwargs)
        if mode == "sync":
            kwargs["non_blocking"] = False
            _count("to")
            return orig_to(self, *args, **kwargs)
        snapshot = host_snapshot(self, _target_dtype(args, kwargs), max_bytes)
        if snapshot is None:
            _count("large")
            return orig_to(self, *args, **kwargs)
        kept.append(snapshot)
        _count("to")
        return orig_to(snapshot, target, non_blocking=True)

    def copy_(self, src, *args, **kwargs):
        non_blocking = kwargs.get("non_blocking") is True or (
            len(args) > 0 and args[0] is True
        )
        if (
            not non_blocking
            or not isinstance(src, torch.Tensor)
            or src.device.type != "cpu"
            or self.device.type == "cpu"
        ):
            return orig_copy(self, src, *args, **kwargs)
        if mode == "sync":
            _count("copy")
            return orig_copy(self, src, non_blocking=False)
        snapshot = host_snapshot(src, self.dtype, max_bytes)
        if snapshot is None:
            _count("large")
            return orig_copy(self, src, *args, **kwargs)
        kept.append(snapshot)
        _count("copy")
        return orig_copy(self, snapshot, non_blocking=True)

    torch.Tensor.to = to
    torch.Tensor.copy_ = copy_
    log.info("Spec step diag h2d-keep: installed mode=%s", mode)
    return True


def uninstall() -> None:
    """Restore the wrapped methods (tests)."""
    if _STATE:
        torch.Tensor.to = _STATE["orig_to"]
        torch.Tensor.copy_ = _STATE["orig_copy"]
        _STATE.clear()
