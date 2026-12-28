# SPDX-License-Identifier: Apache-2.0
"""Lossless backing for the *decode's* full-attention stage pool.

A landing reads into ordinary registered pages. Only after the native read
has settled may a CPU worker encode those pages. Keep the landing invisible
until encoding is complete and all decode ranks have voted. During recall,
materialize only the requested range into new physical slots. Keep those
slots until the native send settles, even if the logical branch goes away.
Window and draft pools continue to use their own unmodified page IDs.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import numpy as np

from sglang_tpu.hicache_compress_codec import (
    DECODE_SCRATCH_PADDING_BYTES,
    FP8LosslessCodec,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class StageBudget:
    # Average resident bytes per logical page as a fraction of raw bytes.
    ratio: float = 1.0
    # Physically registered blocks shared by in-flight landings and recalls.
    slots: int = 0
    workers: int = 1

    def __post_init__(self):
        if not 1 <= self.workers <= 4:
            raise ValueError("Stage codec requires one to four workers per direction")
        if not 0 < self.ratio <= 1 or self.slots < 0:
            raise ValueError("Invalid stage compression budget")
        if self.ratio < 1 and not self.slots:
            raise ValueError("Compressed stage pools require registered staging pages")

    def cost(self, size: int) -> int:
        return math.ceil(size * self.ratio)

    def fixed(self, size: int) -> int:
        return self.slots * size if self.ratio < 1 else 0


class _PageWorkers:
    """The caller works on one stripe and owns all slots until join."""

    def __init__(self, workers, name):
        self.workers = workers
        self.name = name
        self._calls = self._pages = self._elapsed_ns = 0
        self.helpers = (
            ThreadPoolExecutor(max_workers=workers - 1, thread_name_prefix=name)
            if workers > 1
            else None
        )

    def run(self, process, pages, slots):
        start = time.monotonic_ns()
        self._dispatch(process, pages, slots)
        # One coordinator per direction. Report completed operations only.
        self._elapsed_ns += time.monotonic_ns() - start
        self._pages += len(pages)
        self._calls += 1
        if self._calls & (self._calls - 1) == 0:
            logger.info(
                "[dram-offload] %s workers=%d calls=%d pages=%d time_ms=%.3f",
                self.name,
                self.workers,
                self._calls,
                self._pages,
                self._elapsed_ns / 1e6,
            )

    def _dispatch(self, process, pages, slots):
        if len(pages) != len(slots):
            raise ValueError("Mismatched stage pages and slots")
        # Small transfers cost less than a dispatch. Slice both ID lists
        # together so that even non-contiguous, reversed reads stay paired.
        lanes = min(self.workers, len(pages) // 2)
        if lanes < 2:
            process(pages, slots)
            return
        futures = []
        try:
            for i in range(1, lanes):
                futures.append(
                    self.helpers.submit(process, pages[i::lanes], slots[i::lanes])
                )
            process(pages[::lanes], slots[::lanes])
        finally:
            # Drain every accepted stripe on partial submit, codec failure
            # or budget exhaustion, before a rollback can recycle its slots.
            if futures:
                wait(futures)
        for future in futures:
            future.result()


class CompressedStagePool:
    """Adapter for the stage host-read interface. No device DMA or radix state."""

    def __init__(self, native: Any, page_bytes: int, pages: int, budget: StageBudget):
        self._native = native
        self._limit = pages * budget.cost(page_bytes)
        self._used = 0
        self._values: dict[int, bytes] = {}
        self._available = list(range(budget.slots))
        self._leases: dict[str, list[int]] = {}
        self._reserved = set()
        self._lock = threading.Lock()
        # Only the channel owner manipulates native requests and futures.
        self._receiving = {}
        self._encoding = {}
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="stage-kv")
        self._reader = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="stage-restore"
        )
        impl = native._mgr._impl
        if hasattr(impl, "layer_block_byte_size"):
            sizes = tuple(
                int(impl.layer_block_byte_size(i)) for i in range(native.layer_num)
            )
        else:
            sizes = tuple(
                int(t.nbytes) // int(t.shape[0]) for (t,) in native._device_tensors
            )
        if (
            len(sizes) != native.layer_num
            or not sizes
            or min(sizes) <= 0
            or sum(sizes) != page_bytes
        ):
            raise ValueError("Stage and registered layer sizes disagree")

        def blocks(slot):
            if hasattr(impl, "get_block_host_pointer"):
                return tuple(
                    int(impl.get_block_host_pointer(i, 0, slot))
                    for i in range(len(sizes))
                )
            return tuple(
                int(native._mgr.get_block_ref(i, slot, 0)["ptr"])
                for i in range(len(sizes))
            )

        self._ptrs = [blocks(slot) for slot in self._available]
        ranges = sorted(
            (p, p + n) for ptrs in self._ptrs for p, n in zip(ptrs, sizes, strict=True)
        )
        if ranges[0][0] <= 0 or any(a[1] > b[0] for a, b in pairwise(ranges)):
            raise ValueError("Invalid or overlapping registered host blocks")
        self._codec = FP8LosslessCodec(sizes)
        logger.info(
            "[dram-offload] compressed stage pool: %d staging pages, %d logical pages, %d payload bytes, native codec %s",
            budget.slots,
            pages,
            self._limit,
            self._codec.using_native,
        )
        # Keep recall independent of the landing queue, including its helpers.
        self._encoders = _PageWorkers(budget.workers, "stage-encode-lane")
        self._decoders = _PageWorkers(budget.workers, "stage-restore-lane")
        self._raw_bytes = page_bytes
        self._encoded = self._fallback = self._stored_bytes = self._restored = 0

    def host_control_address(self, ip):
        return self._native.host_control_address(ip)

    def _take(self, key, count):
        with self._lock:
            if key in self._leases:
                raise ValueError("Duplicate stage request")
            if count <= 0 or count > len(self._available):
                raise BufferError("Stage transfer exceeds free registered blocks")
            slots = self._available[-count:]
            del self._available[-count:]
            self._leases[key] = slots
            return slots

    def release(self, key):
        with self._lock:
            self._available.extend(self._leases.pop(key))

    def drop(self, page):
        # Called for both eviction and rollback, before the logical ID is reused.
        with self._lock:
            self._used -= len(self._values.pop(page, b""))

    def reserve(self, key, count):
        # Only the scheduler reserves and starts landings. Recalls compete
        # for the same slots via _take, but cannot take a reservation.
        try:
            self._take(key, count)
        except BufferError:
            return False
        self._reserved.add(key)
        return True

    def cancel_reservation(self, key):
        if key in self._reserved:
            self._reserved.remove(key)
            self.release(key)

    def start_read(self, key, uuid, endpoint, remote, local):
        if len(remote) != len(local) or len(set(local)) != len(local):
            raise ValueError("Invalid landing ID list")
        slots = self._leases[key]
        if len(slots) != len(local) or key not in self._reserved:
            raise ValueError("Landing has no matching staging reservation")
        self._reserved.remove(key)
        try:
            self._native.start_read(key, uuid, endpoint, remote, slots)
        except BaseException:
            self.release(key)
            raise
        self._receiving[key] = tuple(local)

    def _encode(self, key, pages):
        slots = self._leases[key]
        # Keep both sampling windows in landing order. Publish the last
        # code table before any independent page workers can use it.
        limit = self._codec.refresh_pages or self._codec.calibration_pages
        warm = min(len(pages), max(0, limit - self._encoded))
        if warm:
            self._encode_pages(pages[:warm], slots[:warm])
        if warm < len(pages):
            self._encoders.run(self._encode_pages, pages[warm:], slots[warm:])

    def _encode_pages(self, pages, slots):
        scratch = self._codec.make_scratch()
        for slot, page in zip(slots, pages, strict=True):
            n, raw = self._codec.compress_from_ptrs(self._ptrs[slot], scratch)
            payload = bytes(memoryview(scratch.io_buf)[:n])
            with self._lock:
                if page in self._values:
                    raise RuntimeError("Duplicate logical KV page")
                if self._used + n > self._limit:
                    # No hidden spill or eviction. Let the normal all-rank
                    # vote abort the landing and release each provisional ID.
                    raise BufferError("Compressed stage budget exhausted")
                self._values[page] = payload
                self._used += n
                self._encoded += 1
                self._stored_bytes += n
                self._fallback += int(raw)
                if self._encoded & (self._encoded - 1) == 0:
                    logger.info(
                        "[dram-offload] stage codec: encoded=%d raw=%d ratio=%.5f resident_bytes=%d restored=%d",
                        self._encoded,
                        self._fallback,
                        self._stored_bytes / (self._raw_bytes * self._encoded),
                        self._used,
                        self._restored,
                    )

    def poll_transfer(self, key):
        if key not in self._encoding:
            status = self._native.poll_transfer(key)
            if status != "received" or key not in self._receiving:
                return status
            try:
                self._encoding[key] = self._worker.submit(
                    self._encode, key, self._receiving[key]
                )
            except RuntimeError:
                return "failed"
        encoding = self._encoding[key]
        if not encoding.done():
            return None
        try:
            encoding.result()
        except Exception:
            logger.exception("Stage landing compression failed for %s", key)
            return "failed"
        return "received"

    def forget_transfer(self, key):
        encoding = self._encoding.get(key)
        if encoding is not None and not encoding.done():
            raise RuntimeError("Stage landing still encoding")
        self._native.forget_transfer(key)
        self._encoding.pop(key, None)
        self._receiving.pop(key, None)
        self.release(key)

    def prepare(self, key, pages, reply, req, offer):
        # Never run CPU compression on the control listener or the decode
        # scheduler. Materialization uses a separate executor so that a long
        # landing cannot starve recalls.
        def serve():
            try:
                slots = self.materialize(key, pages)
            except Exception:
                logger.exception("Cannot restore stage pages for %s", key)
                slots = None
            try:
                reply(key, self, slots, req, offer)
            except Exception:
                logger.exception("Stage reply failed for %s", key)

        try:
            self._reader.submit(serve)
        except RuntimeError:
            return False
        return True

    def materialize(self, key, pages):
        """Return leased native page IDs. Run outside the Raiden control lock."""
        slots = self._take(key, len(pages))
        try:
            self._decoders.run(self._restore_pages, pages, slots)
            with self._lock:
                self._restored += len(slots)
                if self._restored == len(slots):
                    logger.info(
                        "[dram-offload] stage codec first restore: %d pages", len(slots)
                    )
            return slots
        except BaseException:
            self.release(key)
            raise

    def _restore_pages(self, pages, slots):
        buf = np.zeros(self._raw_bytes + 1 + DECODE_SCRATCH_PADDING_BYTES, np.uint8)
        for page, slot in zip(pages, slots, strict=True):
            # Each lane may hold a single stale page while the room closes.
            with self._lock:
                payload = self._values[page]
            buf[: len(payload)] = np.frombuffer(payload, dtype=np.uint8)
            self._codec.decompress_to_ptrs(buf, len(payload), self._ptrs[slot])

    def register_read(self, key, uuid, slots):
        if self._leases.get(key) != slots:
            raise ValueError("Expected materialized physical KV pages")
        self._native.register_read(key, uuid, slots)
