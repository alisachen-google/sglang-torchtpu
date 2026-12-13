"""Host-to-TPU uploads on hot paths must not wait for queued TPU work.

On torch_tpu a blocking H2D copy returns only after every program already
queued on the TPU has finished. In GLM-5.3-Flash MTP the track-id upload in
``_pad_mamba_tracking`` and the row-count uploads waited for the draft or the
whole target verify every round, and the TPU then idled while the host caught
up. Multimodal row placement had the same wait right after the vision encoder
launch, and a P/D decode's admission of a transferred request waited for the
forward in flight. A read-back waits the same way: a P/D decode's preallocation
read its new page indices back from the TPU for a host table. Each case below
queues ~100 ms of TPU work and times the host call: a call that waited for the
queue takes ~100 ms instead of well under 5 ms.

The last case pins the torch_tpu behavior the helpers rely on: a non-blocking
upload copies the host bytes during the call, so callers may reuse or drop the
host tensor right away.
"""

import math
import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase

register_tpu_ci(est_time=60, suite="stage-a-test-tpu-unit", chips=1)

DEV = torch.device("tpu")
QUEUED_MS = 50.0
MAX_HOST_MS = 5.0


def _sync() -> None:
    torch.accelerator.synchronize()


class TestHostUploadDoesNotWait(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        # Big enough that one step takes far longer on the TPU than to launch,
        # so launching the steps builds a backlog instead of draining as it goes.
        cls.a = torch.randn(4096, 4096, device=DEV)
        cls.b = torch.randn(4096, 4096, device=DEV) * 0.01
        cls.iters = 2
        cls._queue_work()  # compiles
        _sync()
        cls.iters = 20
        t0 = time.perf_counter()
        cls._queue_work()
        _sync()
        per_iter_ms = (time.perf_counter() - t0) * 1e3 / cls.iters
        cls.iters = max(20, math.ceil(2 * QUEUED_MS / per_iter_ms))

    @classmethod
    def _queue_work(cls) -> torch.Tensor:
        x = cls.a
        for _ in range(cls.iters):
            x = torch.tanh(x @ cls.b)
        return x

    def _assert_no_wait(self, name, call):
        call()  # the first call may compile; time a warm one
        _sync()
        self._queue_work()
        t0 = time.perf_counter()
        out = call()
        host_ms = (time.perf_counter() - t0) * 1e3
        remaining_t0 = time.perf_counter()
        _sync()
        remaining_ms = (time.perf_counter() - remaining_t0) * 1e3
        self.assertLess(
            host_ms,
            MAX_HOST_MS,
            f"{name} took {host_ms:.1f} ms while TPU work was queued "
            f"({remaining_ms:.1f} ms of it left afterwards): it waited for the queue",
        )
        # Guard the measurement itself: the work must still have been queued.
        self.assertGreater(
            remaining_ms,
            QUEUED_MS,
            f"only {remaining_ms:.1f} ms of TPU work was left after {name} "
            f"returned in {host_ms:.1f} ms; the test did not queue enough work",
        )
        return out

    def test_upload(self):
        from sglang_tpu.host_upload import upload

        src = torch.arange(8, dtype=torch.int32)
        out = self._assert_no_wait("upload", lambda: upload(src, DEV))
        self.assertEqual(out.cpu().tolist(), list(range(8)))

    def test_device_scalar_first_upload(self):
        from sglang_tpu.host_upload import device_scalar

        # Each call takes a value not cached yet, so it exercises the upload.
        values = iter(range(1_000_000, 1_000_010))
        out = self._assert_no_wait(
            "device_scalar", lambda: device_scalar(next(values), torch.int32, DEV)
        )
        self.assertEqual(out.item(), 1_000_001)

    def test_pad_mamba_tracking(self):
        """Bug regression: this upload ran just before every verify and waited
        for the draft still queued on the TPU (about 1.5 ms per round)."""
        from sglang_tpu.compilation.compiled_forward_shim import _pad_mamba_tracking

        def call():
            batch = SimpleNamespace(
                seq_lens=torch.zeros(8, dtype=torch.int64, device=DEV),
                mamba_track_indices=torch.tensor([3, 5, 7], dtype=torch.int64),
            )
            _pad_mamba_tracking(batch, 8)
            return batch

        batch = self._assert_no_wait("_pad_mamba_tracking", call)
        self.assertEqual(batch.mamba_track_indices.device.type, DEV.type)
        self.assertEqual(
            batch.mamba_track_indices.cpu().tolist(), [3, 5, 7, 0, 0, 0, 0, 0]
        )

    def test_scatter_mm_on_device(self):
        """Bug regression: the host-built row indices and mask were uploaded
        blocking right after the vision encoder launch, so the host waited for
        the encoder before it could prepare the next prefill chunk."""
        from sglang_tpu.mm_embed_tpu import scatter_mm_on_device

        rows = torch.tensor([1, 4, 6])
        mask = torch.zeros(8, 1, dtype=torch.bool)
        mask[rows] = True
        src = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4).to(DEV)
        dest = torch.full((8, 4), -1.0, dtype=torch.bfloat16, device=DEV)

        self._assert_no_wait(
            "scatter_mm_on_device", lambda: scatter_mm_on_device(dest, mask, src)
        )
        expected = torch.full((8, 4), -1.0, dtype=torch.bfloat16)
        expected[rows] = src.cpu()
        self.assertTrue(torch.equal(dest.cpu(), expected))

    def test_decode_prebuilt_first_token(self):
        """Bug regression: a P/D decode uploaded an arriving request's first
        token blocking, so every admission waited out the forward in flight
        and the next step was issued to an idle TPU."""
        from sglang.srt.disaggregation.decode_schedule_batch_mixin import (
            ScheduleBatchDisaggregationDecodeMixin,
        )

        mixin = "sglang.srt.disaggregation.decode_schedule_batch_mixin"
        seeded = []

        def seed(batch, last_tokens, future_map):
            seeded.append(last_tokens)
            return last_tokens

        class Batch(ScheduleBatchDisaggregationDecodeMixin):
            def __init__(self):
                self.device = DEV
                self.tree_cache = None
                self.reqs = [
                    SimpleNamespace(
                        output_ids=[7, token], swa_branching_seqlen=None, grammar=None
                    )
                    for token in (11, 22)
                ]
                self.spec_algorithm = SimpleNamespace(build_disagg_draft_input=seed)

        def call():
            Batch().process_prebuilt(MagicMock())
            return seeded[-1]

        with (
            patch(f"{mixin}.checkpoint_kv_cache"),
            # No host staging: the token goes to the batch's device, as on a
            # speculative P/D decode.
            patch(
                f"{mixin}.current_platform",
                SimpleNamespace(get_batch_input_device=lambda batch: None),
            ),
        ):
            out = self._assert_no_wait("process_prebuilt", call)
        self.assertEqual(out.device.type, DEV.type)
        self.assertEqual(out.cpu().tolist(), [11, 22])

    def test_decode_prealloc_request_table_write(self):
        """Bug regression: a P/D decode uploaded an arriving request's page
        indices and read them back to write its host request table, so every
        preallocation waited out the forward in flight."""
        from sglang.srt.disaggregation.decode import (
            DecodeReqToTokenPool,
            alloc_for_decode_prealloc,
        )
        from sglang.srt.managers.schedule_batch import ReqKvInfo
        from sglang.srt.mem_cache.static_kv_storage import StaticKVStorage
        from sglang_tpu.allocator_tpu import TpuPagedTokenToKVPoolAllocator

        page_size, fill_len = 16, 64
        allocator = TpuPagedTokenToKVPoolAllocator(
            size=64 * page_size,
            page_size=page_size,
            dtype=torch.bfloat16,
            device=DEV,
            kvcache=None,
            need_sort=False,
        )
        storage = StaticKVStorage(None, allocator)
        table = DecodeReqToTokenPool(
            size=2,
            max_context_len=fill_len,
            device=str(DEV),
            enable_memory_saver=False,
            pre_alloc_size=2,
        )
        self.assertEqual(table.req_to_token.device.type, "cpu")

        def call():
            kv_loc = alloc_for_decode_prealloc(
                storage,
                allocator,
                req=SimpleNamespace(kv=ReqKvInfo()),
                fill_len=fill_len,
                delta_len=fill_len,
                prefix_len=0,
                total_prefix_len=0,
                prefix_indices=None,
                uses_swa_tail=False,
                window_tails={},
                req_to_token_pool=table,
            )
            # The write DecodePreallocQueue._pre_alloc does with them.
            table.write((1, slice(0, fill_len)), kv_loc)
            return kv_loc

        kv_loc = self._assert_no_wait("decode preallocation", call)
        self.assertEqual(table.req_to_token[1, :fill_len].tolist(), kv_loc.tolist())

    def test_upload_copies_host_bytes_at_call_time(self):
        from sglang_tpu.host_upload import upload

        for _ in range(5):
            src = torch.full((8,), 7, dtype=torch.int32)
            self._queue_work()
            out = upload(src, DEV)
            # The copy has not run yet; the bytes it sends must already be taken.
            src.fill_(-1)
            del src
            _sync()
            self.assertEqual(out.cpu().tolist(), [7] * 8)


if __name__ == "__main__":
    unittest.main()
