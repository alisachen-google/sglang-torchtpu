"""A P/D decode on TPU computes an arriving request's page indices on the host
and writes them into a request table that lives on the host too, so they reach
the table as the allocator computed them.

Uploading them first made the table write read them back. On torch_tpu a
read-back returns only once the device has run everything queued, so every
preallocation sat out the forward in flight and the next step was issued to an
idle device.

"meta" stands in for the TPU here: a meta tensor carries no data, so reading
device indices back to the host raises.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.disaggregation.decode import (
    DecodeReqToTokenPool,
    alloc_for_decode_prealloc,
)
from sglang.srt.managers.schedule_batch import ReqKvInfo
from sglang.srt.mem_cache.allocator import swa
from sglang.srt.mem_cache.static_kv_storage import StaticKVStorage
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.allocator_tpu import TpuPagedTokenToKVPoolAllocator
from sglang_tpu.tpu_platform import TpuSRTPlatform

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

PAGE = 4
NUM_PAGES = 16
FILL_LEN = 5 * PAGE
SWA_TAIL = 2 * PAGE


def _host_table():
    # A TPU engine's request table is host-resident.
    table = DecodeReqToTokenPool(
        size=2,
        max_context_len=NUM_PAGES * PAGE,
        device="tpu:0",
        enable_memory_saver=False,
        pre_alloc_size=2,
    )
    assert table.req_to_token.device.type == "cpu"
    return table


def _paged_allocator():
    return TpuPagedTokenToKVPoolAllocator(
        size=NUM_PAGES * PAGE,
        page_size=PAGE,
        dtype=torch.bfloat16,
        device="meta",
        kvcache=None,
        need_sort=False,
    )


def _swa_allocator(device="meta"):
    kv_pool = SWAKVPool(
        size=NUM_PAGES * PAGE,
        size_swa=NUM_PAGES * PAGE,
        page_size=PAGE,
        dtype=torch.bfloat16,
        head_num=1,
        head_dim=8,
        swa_attention_layer_ids=[1],
        full_attention_layer_ids=[0],
        device="cpu",
    )
    return swa.SWATokenToKVPoolAllocator(
        size=NUM_PAGES * PAGE,
        size_swa=NUM_PAGES * PAGE,
        page_size=PAGE,
        dtype=torch.bfloat16,
        device=device,
        kvcache=kv_pool,
        need_sort=False,
    )


def _prealloc(allocator, *, swa_tail, table):
    """One arriving request's preallocation, as `DecodePreallocQueue._pre_alloc`
    asks for it."""
    return alloc_for_decode_prealloc(
        StaticKVStorage(None, allocator),
        allocator,
        req=SimpleNamespace(kv=ReqKvInfo()),
        fill_len=FILL_LEN,
        delta_len=FILL_LEN,
        prefix_len=0,
        total_prefix_len=0,
        prefix_indices=None,
        uses_swa_tail=swa_tail is not None,
        window_tails=(
            {}
            if swa_tail is None
            else dict.fromkeys(allocator.window_pool_names(), swa_tail)
        ),
        req_to_token_pool=table,
    )


class TestDecodePreallocHostIndices(CustomTestCase):
    def setUp(self):
        # The SWA allocator takes its inner allocators, and where its
        # full-to-SWA mapping lives, from the platform.
        for tpu in (
            patch.object(swa, "_is_tpu", True),
            patch.object(swa, "current_platform", TpuSRTPlatform()),
            patch.object(
                swa,
                "TpuPagedTokenToKVPoolAllocator",
                TpuPagedTokenToKVPoolAllocator,
                create=True,
            ),
        ):
            tpu.start()
            self.addCleanup(tpu.stop)

    def _allocators(self):
        return (
            ("paged", _paged_allocator, None),
            ("swa_tail", _swa_allocator, SWA_TAIL),
        )

    def test_indices_for_a_host_table_are_written_without_a_read_back(self):
        for name, make_allocator, swa_tail in self._allocators():
            with self.subTest(name):
                table = _host_table()
                kv_loc = _prealloc(make_allocator(), swa_tail=swa_tail, table=table)

                self.assertEqual(kv_loc.device.type, "cpu")
                # Pages 1..5 of a fresh pool; page 0 is the padding page.
                self.assertEqual(kv_loc.tolist(), list(range(PAGE, PAGE + FILL_LEN)))
                # The write `_pre_alloc` does with them.
                table.write((1, slice(0, len(kv_loc))), kv_loc)
                self.assertEqual(
                    table.req_to_token[1, :FILL_LEN].tolist(), kv_loc.tolist()
                )

    def test_indices_stay_on_the_device_without_a_host_table(self):
        device_table = SimpleNamespace(
            req_to_token=torch.empty(2, NUM_PAGES * PAGE, device="meta")
        )
        for name, make_allocator, swa_tail in self._allocators():
            for table in (None, device_table):
                with self.subTest(name, table=table is not None):
                    kv_loc = _prealloc(make_allocator(), swa_tail=swa_tail, table=table)
                    self.assertEqual(kv_loc.device.type, "meta")
                    self.assertEqual(len(kv_loc), FILL_LEN)

    def test_swa_tail_takes_the_same_pages_and_mapping_either_way(self):
        on_host, on_device = _swa_allocator(), _swa_allocator()
        kv_loc = _prealloc(on_host, swa_tail=SWA_TAIL, table=_host_table())
        _prealloc(on_device, swa_tail=SWA_TAIL, table=None)

        for inner in ("full_attn_allocator", "swa_attn_allocator"):
            self.assertEqual(
                getattr(on_host, inner).free_pages.tolist(),
                getattr(on_device, inner).free_pages.tolist(),
            )
        mapping = on_host.full_to_swa_index_mapping
        self.assertTrue(torch.equal(mapping, on_device.full_to_swa_index_mapping))
        # Only the window's tail is bound to sliding-window pages.
        self.assertTrue((mapping[kv_loc[-SWA_TAIL:].long()] > 0).all())
        self.assertFalse(mapping[kv_loc[:-SWA_TAIL].long()].any())


class TestSwaTailHostReturnNeedsHostIndices(CustomTestCase):
    def test_an_allocator_that_computes_on_the_device_refuses(self):
        with (
            patch.object(swa, "_is_tpu", False),
            patch.object(swa, "_is_npu", False),
            patch.object(
                swa,
                "current_platform",
                SimpleNamespace(get_paged_allocator_cls=lambda: None),
            ),
        ):
            allocator = _swa_allocator(device="cpu")
            self.assertFalse(allocator.extend_indices_on_host)
            zero = torch.zeros(1, dtype=torch.int64)
            seq = torch.tensor([FILL_LEN], dtype=torch.int64)
            with self.assertRaisesRegex(AssertionError, "host indices"):
                allocator.alloc_extend_swa_tail(
                    zero,
                    zero,
                    seq,
                    seq,
                    zero - 1,
                    FILL_LEN,
                    swa_tail_len=SWA_TAIL,
                    return_host=True,
                )
            # Nothing was taken before the refusal.
            self.assertEqual(allocator.full_available_size(), NUM_PAGES * PAGE)


if __name__ == "__main__":
    unittest.main()
