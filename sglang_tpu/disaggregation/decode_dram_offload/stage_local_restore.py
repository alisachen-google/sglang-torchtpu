"""Restore a pinned PP prefix on the TP decode that already hosts it.

The offerer pins every stage's FULL blocks and admits at most one room. A
worker per rank redistributes head runs on a separate CPU group. Only the
receiver, once the previous forward has released its pages, can start DMA.
The normal transfer still owns the full SWA window and the final page.
"""

from __future__ import annotations

import concurrent.futures
import logging
import math
import mmap
import os
import socket
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch.distributed as dist

from sglang_tpu.disaggregation.decode_dram_offload.rank_lockstep import (
    RankLockstep,
    alloc_host_pages_agreed,
    push_manifest,
)
from sglang_tpu.disaggregation.decode_dram_offload.stage_pool_builder import (
    stage_pool_layout,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class HeadExchange:
    """The TP layer for each (stage, stage layer), bytes per TP layer page."""

    layers: tuple[tuple[int, ...], ...]
    run_bytes: int

    @classmethod
    def plan(cls, stages, target):
        """Require equal-width TP splits, with every D layer covered once."""
        if not stages or not target.full_tags or not target.tensors:
            return None
        ranks = len(stages)
        dtype, shape = target.tensors[0]
        if len(shape) != 4 or shape[0] % 2 or shape[-1] % 128:
            return None
        expected = (dtype, (shape[0] * ranks, *shape[1:]))
        tags = target.full_tags
        width, extra = divmod(len(tags), ranks)
        if (
            extra
            or not width
            or len(set(tags)) != len(tags)
            or target.tensors != ((dtype, shape),) * len(tags)
            or target.page_bytes <= 0
            or target.page_bytes % len(tags)
        ):
            return None
        layers = []
        for rank, src in enumerate(stages):
            if (
                src is None
                or src.stage != rank
                or src.stages != ranks
                or src.window
                or src.tensors != (expected,) * width
                or len(src.full_tags) != width
                or not set(src.full_tags).issubset(tags)
                or src.page_bytes != target.page_bytes
            ):
                return None
            layers.append(tuple(tags.index(name) for name in src.full_tags))
        if len({i for row in layers for i in row}) != len(tags):
            return None
        return cls(tuple(layers), target.page_bytes // len(tags))

    def pack(self, source, pages, out):
        """Each source block consists of one contiguous run per destination."""
        for layer in range(len(self.layers[0])):
            for j, page in enumerate(pages):
                data = source.read_block_bytes(layer, page)
                out[:, layer, j, :] = np.frombuffer(data, dtype=np.uint8).reshape(
                    len(self.layers), self.run_bytes
                )

    def unpack(self, target, pages, received, *, check=False):
        for stage, row in enumerate(self.layers):
            for index, layer in enumerate(row):
                for j, page in enumerate(pages):
                    data = received[stage, index, j].tobytes()
                    if check:
                        if target.read_block_bytes(layer, page) != data:
                            raise ValueError("local FULL restore readback mismatch")
                    else:
                        target.write_block_bytes(layer, page, data)


def _shared_strips(rank, group, vote, shape):
    """Map anonymous, preallocated strips for the senders. Only rank 0 creates
    the memfd, and it keeps the descriptor open through the mapping vote.
    A PID namespace or quota preventing this leaves the native path intact.
    """
    nbytes = math.prod(shape)
    fd = region = None
    owner = [None]
    try:
        if rank == 0:
            try:
                fd = os.memfd_create("sglang-stage-restore", os.MFD_CLOEXEC)
                os.fchmod(fd, 0o600)
                os.posix_fallocate(fd, 0, nbytes)
                info = os.fstat(fd)
                owner[0] = (os.getpid(), fd, info.st_dev, info.st_ino)
            except (OSError, AttributeError, OverflowError):
                logger.warning(
                    "[dram-offload] cannot allocate local FULL exchange", exc_info=True
                )
        dist.broadcast_object_list(owner, src=0, group=group)
        if owner[0] is None:
            return None
        pid, number, dev, ino = owner[0]
        try:
            if rank != 0:
                fd = os.open(f"/proc/{pid}/fd/{number}", os.O_RDWR | os.O_CLOEXEC)
            info = os.fstat(fd)
            if (info.st_dev, info.st_ino, info.st_size) == (dev, ino, nbytes):
                region = mmap.mmap(fd, nbytes)
        except (OSError, ValueError, OverflowError):
            logger.warning(
                "[dram-offload] cannot map local FULL exchange", exc_info=True
            )
        if not vote.all(region is not None):
            if region is not None:
                region.close()
            return None
        return np.ndarray(shape, dtype=np.uint8, buffer=region)
    finally:
        if fd is not None:
            os.close(fd)


def prefix_pages(offer, full, side, prefix_len, page_size, capacity):
    """The offered pages after any existing radix hit, before the window."""
    if prefix_len < 0 or prefix_len % page_size or not side:
        return ()
    start = prefix_len // page_size
    n = min(len(offer) - start, len(full) - len(side))
    if n <= 0 or len(set(full)) != len(full) or not all(0 < p < capacity for p in full):
        return ()
    return offer[start : start + n]


@dataclass
class Restore:
    room: int
    source: tuple[int, ...]
    indices: Any
    future: concurrent.futures.Future | None = None
    # A timeout is not an acknowledgement. Quarantine both ends until settled.
    pending: Any = None

    def active(self):
        return self.future is None or not self.future.done() or self.pending is not None

    def failed(self):
        return (
            self.future is not None
            and self.future.done()
            and (self.future.exception() is not None or not self.future.result())
        )


class StageLocalRestore:
    """Single-flight admission in scheduler order, work in receiver order.

    Only the scheduler calls reserve and close. The listener may check the
    Restore in a Receive, but never waits for a collective or a device event.
    """

    def __init__(
        self,
        *,
        pools,
        host,
        pipeline,
        lockstep,
        page_size,
        buffer_pages,
        min_pages,
        verify=False,
        tracer=None,
    ):
        if buffer_pages <= 0 or min_pages <= 0:
            raise ValueError("local restore needs positive buffer and minimum pages")
        self.pools, self.host, self.pipeline = pools, host, pipeline
        self.lockstep, self.page_size = lockstep, page_size
        self.buffer_pages, self.min_pages = buffer_pages, min_pages
        # Split the configured shared memory between the strip being read
        # and the one being filled. A one-page budget keeps both fences.
        self.banks = min(2, buffer_pages)
        self.strip_pages = buffer_pages // self.banks
        self.verify, self.tracer = verify, tracer
        self.slot = None
        self.initialized = False
        self.exchange = None
        self.worker = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="stage-restore"
        )

    def _connect(self):
        """Once, with pools populated. A separate group keeps collective order
        independent of the scheduler. Restrict this to a single TP host."""
        rank, ranks = self.pools.rank, self.pools.decode_ranks
        pipe = self.pipeline
        if not self.lockstep.all(
            dist.is_initialized()
            and dist.is_gloo_available()
            and ranks > 1
            and dist.get_world_size() == ranks
            and dist.get_rank() == rank
            and pipe.manager.attn_tp_size == ranks
            and pipe.manager.pp_size == 1
            and not pipe.producer
            and not pipe.early_parts
            and not pipe.stage_parts
            and pipe.stripe is None
            and self.pools.has(rank)
            and not self.pools.has(rank, draft=True)
            and self.strip_pages <= self.host.transfer.num_host_pages
        ):
            return
        self.source = self.pools.transfer(rank)
        target = stage_pool_layout(self.host, stage=0, stages=1, pipeline=pipe)
        dst = self.host.transfer._mgr
        if not self.lockstep.all(
            callable(getattr(self.source._mgr, "read_block_bytes", None))
            and callable(getattr(dst, "write_block_bytes", None))
            and (not self.verify or callable(getattr(dst, "read_block_bytes", None)))
        ):
            return
        self.group = dist.new_group(backend="gloo")
        self.vote = RankLockstep(self.group)
        items = [None] * ranks
        settings = (
            target,
            socket.gethostname(),
            self.page_size,
            self.buffer_pages,
            self.min_pages,
            self.verify,
        )
        dist.all_gather_object(
            items, (settings, self.pools.local_full_layout), group=self.group
        )
        if (
            any(other != settings for other, _ in items)
            or not target.full_tags
            or not target.tensors
            or target.tensors[0][1][-1] != self.page_size
        ):
            return
        self.exchange = HeadExchange.plan([src for _, src in items], target)
        if self.exchange is not None:
            shape = (
                self.banks,
                ranks,
                ranks,
                len(self.exchange.layers[0]),
                self.strip_pages,
                self.exchange.run_bytes,
            )
            self.strips = _shared_strips(rank, self.group, self.vote, shape)
            if self.strips is None:
                self.exchange = None
                return
            self.capacity = min(t.shape[0] for t in pipe.tensors)
            logger.info(
                "[dram-offload] local FULL restore ready, %d pages per strip, %d strips",
                self.strip_pages,
                self.banks,
            )

    def reserve(self, room, offer, held_tokens=0):
        """All ranks see the same offers. Never enqueue behind a busy room."""
        if len(offer) < self.min_pages:
            return
        if self.initialized and self.exchange is None:
            return
        slot = self.slot
        if not self.lockstep.all(
            len(offer) - held_tokens // self.page_size >= self.min_pages
            and (slot is None or (not slot.active() and not slot.failed()))
        ):
            return
        if not self.initialized:
            self._connect()
            self.initialized = True
            if self.exchange is None:
                logger.info(
                    "[dram-offload] local FULL restore unavailable, using pipeline receive"
                )
                return
        indices = alloc_host_pages_agreed(
            lockstep=self.lockstep,
            pools=[(self.host, self.strip_pages * self.page_size)],
        )
        if indices is not None:
            self.slot = Restore(room, tuple(offer), indices[0])

    def activate(self, room, full, side, prefix_len):
        """Called at the same fence as the native request, after any page move."""
        slot = self.slot
        if slot is None or slot.room != room or slot.future is not None:
            return 0, None
        pages = prefix_pages(
            slot.source, full, side, prefix_len, self.page_size, self.capacity
        )
        if len(pages) < self.min_pages:
            pages = ()
        device = tuple(full[: len(pages)])
        slot.future = self.worker.submit(self._run, slot, pages, device, prefix_len)
        return len(pages), slot

    def close(self, room):
        # Even a room cancelled before activation must take part in the vote.
        self.activate(room, (), (), 0)

    def drain(self):
        """Scheduler only. A timed out DMA can still write into both pools."""
        slot = self.slot
        if (
            slot is None
            or slot.future is None
            or not slot.future.done()
            or slot.pending is None
        ):
            return
        try:
            if not slot.pending.query():
                return
        except TimeoutError:
            return
        except RuntimeError:
            # A ready Raiden event also reports a failed DMA through query().
            logger.exception("[dram-offload] local FULL DMA failed after timeout")
        self.host.free(slot.indices)
        slot.pending = None

    def active(self, room):
        slot = self.slot
        return slot is not None and slot.room == room and slot.active()

    def _run(self, slot, pages, device, prefix_len):
        t0 = time.monotonic()
        try:
            # A delayed or cancelled rank must never write a different strip.
            key = push_manifest(pages, int(slot.room), int(prefix_len), device)
            if not self.vote.agree(key):
                raise RuntimeError("decode ranks disagree on local restore")
            if not pages:
                return True
            costs = self._copy(slot, pages, device)
            if self.pools.rank == 0 and self.tracer is not None:
                self.tracer.emit(
                    "local_full_restore",
                    room=slot.room,
                    pages=len(pages),
                    took=time.monotonic() - t0,
                    verified=self.verify,
                    **costs,
                )
            return True
        except Exception:
            logger.exception(
                "[dram-offload] local FULL restore failed, room %s", slot.room
            )
            return False
        finally:
            if slot.pending is None:
                self.host.free(slot.indices)

    def _copy(self, slot, pages, device):
        transfer = self.host.transfer
        layout = self.exchange
        host = (slot.indices[:: self.page_size] // self.page_size).tolist()
        rank = self.pools.rank
        read = write = upload = check = inflight_pack = 0.0
        stride = self.strip_pages

        def publish(pos, bank):
            nonlocal read
            src = pages[pos : pos + stride]
            outgoing = self.strips[bank, rank, :, :, : len(src), :]
            start = time.monotonic()
            layout.pack(self.source._mgr, src, outgoing)
            read += time.monotonic() - start

        for tile, pos in enumerate(range(0, len(pages), stride)):
            bank = tile % self.banks
            dst = list(device[pos : pos + stride])
            scratch = host[: len(dst)]
            # The first strip has no preceding completion vote. With only
            # one strip, wait for readers before reusing the same bytes.
            if tile == 0 or self.banks == 1:
                ready = False
                try:
                    publish(pos, bank)
                    ready = True
                finally:
                    if not self.vote.all(ready) and ready:
                        raise RuntimeError("peer failed to read a FULL strip")
            incoming = self.strips[bank, :, rank, :, : len(dst), :]
            done = False
            try:
                start = time.monotonic()
                layout.unpack(transfer._mgr, scratch, incoming)
                packed = time.monotonic()
                write += packed - start
                event = transfer.load(scratch, dst)
                issued = time.monotonic()
                # Keep the current strip immutable through verification. The
                # next bank holds other source bytes, independent of scratch.
                # Do not return scratch or permit another DMA until this one
                # settles, even when reading the next source fails.
                try:
                    if self.banks == 2 and pos + stride < len(pages):
                        before = read
                        publish(pos + stride, 1 - bank)
                        inflight_pack += read - before
                finally:
                    waiting = time.monotonic()
                    self._wait(slot, event)
                    landed = time.monotonic()
                # Measure dispatch plus the residual wait. The intervening
                # interval can include a DMA that already completed.
                upload += (issued - packed) + (landed - waiting)
                if self.verify:
                    # Overwrite every byte first, so a no-op or partial readback
                    # cannot simply find the expected bytes left by the upload.
                    layout.unpack(transfer._mgr, scratch, np.bitwise_not(incoming))
                    self._wait(slot, transfer.backup(dst, scratch))
                    layout.unpack(transfer._mgr, scratch, incoming, check=True)
                    check += time.monotonic() - landed
                # Commit the next strip and release the current one together.
                done = True
            finally:
                if not self.vote.all(done) and done:
                    raise RuntimeError("peer failed to restore a FULL strip")
        return {
            "read_s": read,
            "write_s": write,
            "upload_s": upload,
            "check_s": check,
            "inflight_pack_s": inflight_pack,
        }

    @staticmethod
    def _wait(slot, event):
        slot.pending = event
        try:
            event.synchronize()
        except TimeoutError:
            raise
        except Exception:
            slot.pending = None
            raise
        slot.pending = None
