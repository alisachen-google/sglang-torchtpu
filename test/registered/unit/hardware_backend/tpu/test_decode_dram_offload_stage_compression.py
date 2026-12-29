# SPDX-License-Identifier: Apache-2.0
"""Lossless storage behind the PP decode DRAM host-read interface."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

from sglang_tpu.disaggregation.decode_dram_offload.decode_stage_branches import (
    StagePoolSet,
)
from sglang_tpu.disaggregation.decode_dram_offload.stage_compression import (
    CompressedStagePool,
    StageBudget,
    _PageWorkers,
)
from sglang_tpu.disaggregation.decode_dram_offload.stage_layout_store import (
    StageLayoutStore,
    StagePoolLayout,
)
from sglang_tpu.disaggregation.decode_dram_offload.stage_prefill_ops import (
    StageRecallOps,
)
from sglang_tpu.disaggregation.raiden.serde import PrefixPull, PrefixReady
from sglang_tpu.testing.decode_dram_offload import (
    FakeHostPool,
    FakeHostTransfer,
    _bare_decode_manager,
    sent_frames,
    with_offload,
)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_LAYER = 4096
_BYTES = 2 * _LAYER


class _Native(FakeHostTransfer):
    def __init__(self, slots):
        super().__init__()
        self.buf = np.zeros((slots, 2, _LAYER), np.uint8)
        self.layer_num = 2
        self._mgr = SimpleNamespace(
            _impl=SimpleNamespace(
                layer_block_byte_size=lambda i: _LAYER,
                get_block_host_pointer=lambda i, t, s: self.buf[s, i].ctypes.data,
            )
        )


class TestCompressedStage(CustomTestCase):
    def pool(self, pages=128, slots=4, ratio=0.845, workers=1):
        self.native = _Native(slots)
        pool = CompressedStagePool(
            self.native, _BYTES, pages, StageBudget(ratio, slots, workers)
        )
        for team in (pool._encoders, pool._decoders):
            if team.helpers:
                self.addCleanup(team.helpers.shutdown)
        self.addCleanup(pool._worker.shutdown)
        self.addCleanup(pool._reader.shutdown)
        return pool

    def land(self, pool, pages, values, result="received"):
        key = "victim:p:1:s0"
        self.assertTrue(pool.reserve(key, len(pages)))
        pool.start_read(key, 2, "host", list(range(len(pages))), pages)
        slots = self.native.reads[key]["local_block_ids"]
        self.native.buf[slots] = values
        self.assertIsNone(pool.poll_transfer(key))
        self.native.results[key] = "received"
        end = time.monotonic() + 10
        while (status := pool.poll_transfer(key)) is None and time.monotonic() < end:
            time.sleep(0.001)
        self.assertEqual(status, result)
        pool.forget_transfer(key)
        self.native.buf.fill(0xFF)

    def test_exact_restore_calibrated_raw_and_reused_pages(self):
        pool = self.pool()
        rng = np.random.default_rng(9876)
        data = rng.integers(0, 8, (20, 2, _LAYER), dtype=np.uint8)
        data[-1] = rng.integers(0, 256, (2, _LAYER), dtype=np.uint8)
        for i in range(0, 20, 4):
            self.land(pool, list(range(i, i + 4)), data[i : i + 4])
        self.assertTrue(pool._codec.is_calibrated)
        self.assertLess(len(pool._values[18]), _BYTES)
        self.assertGreaterEqual(len(pool._values[19]), _BYTES)
        pages = [19, 17, 1, 18]
        slots = pool.materialize("recall", pages)
        np.testing.assert_array_equal(self.native.buf[slots], data[pages])
        self.assertFalse(pool.reserve("no-slots", 1))
        pool.register_read("recall", 9, slots)
        for page in range(20):
            pool.drop(page)
        self.assertEqual(pool._used, 0)
        np.testing.assert_array_equal(self.native.buf[slots], data[pages])
        self.native.complete("sent")
        pool.forget_transfer("recall")
        self.land(pool, [1], data[3])
        slots = pool.materialize("next", [1])
        np.testing.assert_array_equal(self.native.buf[slots[0]], data[3])
        pool.release("next")

    def test_thread_count_and_sampling_order_do_not_change_page_bytes(self):
        for workers in (0, 5):
            with self.assertRaises(ValueError):
                StageBudget(0.90, 16, workers)
        data = np.random.default_rng(61).integers(0, 8, (139, 2, _LAYER), np.uint8)
        pages = list(range(len(data)))
        serial = self.pool(pages=256, slots=139)
        self.land(serial, pages, data)
        pool = self.pool(pages=256, slots=139, workers=4)
        self.land(pool, pages[:50], data[:50])
        self.land(pool, pages[50:], data[50:])
        self.assertEqual(pool._codec.active_epoch, 2)
        self.assertEqual(pool._values, serial._values)
        self.assertEqual(pool._used, serial._used)
        selection = [138, 0, 16, 5, 19, 20, 77, 125, 1, 127, 136]
        slots = pool.materialize("mixed", selection)
        np.testing.assert_array_equal(self.native.buf[slots], data[selection])
        pool.release("mixed")
        with self.assertRaises(KeyError):
            pool.materialize("missing", [1, 500, 2, 4, 5, 6, 7, 8])
        self.assertEqual(len(pool._available), 139)

    def test_restore_keeps_all_slots_until_last_worker_even_on_failure(self):
        pool = self.pool(slots=8, workers=2)
        slow, failed, finish = (threading.Event() for _ in range(3))

        def faulty(pages, slots):
            if pages[0] == 0:
                self.assertTrue(slow.wait(5))
                failed.set()
                raise BufferError("full")
            slow.set()
            self.assertTrue(finish.wait(5))

        pool._restore_pages = faulty
        with ThreadPoolExecutor(1) as worker:
            result = worker.submit(pool.materialize, "restore", list(range(8)))
            try:
                self.assertTrue(failed.wait(5))
                with self.assertRaises(TimeoutError):
                    result.result(timeout=0.05)
                self.assertFalse(pool.reserve("early", 1))
            finally:
                finish.set()
            with self.assertRaisesRegex(BufferError, "full"):
                result.result(timeout=5)
        self.assertTrue(pool.reserve("next", 8))
        pool.cancel_reservation("next")

    def test_partial_dispatch_drains_accepted_tasks(self):
        group = _PageWorkers(3, "test")
        self.addCleanup(group.helpers.shutdown)
        called = []
        submit = group.helpers.submit

        def partial(fn, pages, slots):
            if pages[0] == 2:
                raise RuntimeError("shutdown")
            return submit(fn, pages, slots)

        group.helpers.submit = partial
        with self.assertRaisesRegex(RuntimeError, "shutdown"):
            group.run(
                lambda p, s: called.append((p, s)),
                list(range(8)),
                list(range(7, -1, -1)),
            )
        self.assertEqual(called, [([1, 4, 7], [6, 3, 0])])
        with self.assertRaises(ValueError):
            group.run(None, [], [1])

    def test_budget_abort_drops_partial_encoding_and_preserves_held_pages(self):
        pool = self.pool(pages=2, slots=2)
        store = StageLayoutStore(page_size=1, pages=2)
        store.on_drop = pool.drop
        landing = store.reserve(0, [1, 2])
        self.land(pool, landing.new_pages, 1, result="failed")
        self.assertGreater(pool._used, 0)
        store.abort(landing)
        self.assertEqual(pool._used, 0)
        landing = store.reserve(0, [3])
        self.land(pool, landing.new_pages, 3)
        store.commit(landing)
        self.assertIsNone(store.reserve(0, [4, 5], admit=lambda n: False))
        self.assertIn(landing.new_pages[0], pool._values)
        self.assertTrue(pool.reserve("a", 2))
        pool.cancel_reservation("a")
        self.assertTrue(pool.reserve("a", 2))
        self.native.read_error = RuntimeError("no endpoint")
        with self.assertRaises(RuntimeError):
            pool.start_read("a", 1, "host", [1, 2], [5, 6])
        self.assertEqual(len(pool._available), 2)
        with self.assertRaises(KeyError):
            pool.materialize("b", [92])
        self.assertEqual(len(pool._available), 2)

    def test_overlap_and_mismatched_page_sizes_refused(self):
        native = _Native(2)
        for ratio, slots in [(0.0, 1), (1.1, 1), (0.8, 0)]:
            with self.assertRaises(ValueError):
                StageBudget(ratio, slots)
        with self.assertRaises(ValueError):
            CompressedStagePool(native, _BYTES - 1, 2, StageBudget(0.8, 2))
        native._mgr._impl.get_block_host_pointer = lambda *a: native.buf.ctypes.data
        with self.assertRaises(ValueError):
            CompressedStagePool(native, _BYTES, 2, StageBudget(0.8, 2))

    def test_registered_pages_count_against_memory_and_ranks_agree(self):
        layout = StagePoolLayout(
            stage=0, stages=1, tensors=(("uint8", (_LAYER,)),) * 2, page_bytes=_BYTES
        )
        pools = StagePoolSet(
            rank=0,
            decode_ranks=1,
            budget_bytes=10 * _BYTES,
            build_pool=lambda l, n: _Native(n),
            storage=StageBudget(0.5, 2),
        )
        part = SimpleNamespace(layout=layout)
        rank = SimpleNamespace(min_max=lambda row: (row, row), all=bool)
        self.assertEqual(pools.build({0: part}, window_pages=0, lockstep=rank), (16, 0))
        self.assertEqual(len(pools.transfer(0)._available), 2)
        rank.min_max = lambda row: (row, [*row[:3], 0, *row[4:]])
        self.assertIsNone(pools.build({}, window_pages=0, lockstep=rank))

    def test_control_path_only_remaps_full_pages_through_native_completion(self):
        pool = self.pool()
        self.land(pool, [71, 72], 42)
        mgr = with_offload(_bare_decode_manager())
        channel = mgr.dram_offload_channel
        transfers = {
            (s, d): FakeHostTransfer() for s in (False, True) for d in (False, True)
        }
        transfers[False, False] = pool
        channel.bind_stage_pools(
            SimpleNamespace(
                transfer=lambda stage, swa=False, draft=False: transfers[swa, draft],
                has=lambda stage, **kw: True,
            )
        )
        channel.offer_stage_prefix(5, [70, 71, 72], [80])

        def pull(enabled):
            req = PrefixPull(
                room=5,
                stage=0,
                num_pages=2,
                first_page=1,
                reply_endpoint="tcp://x:1",
                accepts_stage_slots=enabled,
            )
            self.assertEqual(PrefixPull.from_frames(req.to_frames()), req)
            if not enabled:
                self.assertNotIn(b"accepts_stage_slots", req.to_frames()[1])
            mgr._message_handlers[req.TAG](req.to_frames())
            pool._reader.submit(lambda: None).result(timeout=5)
            return req, PrefixReady.from_frames(sent_frames(mgr)[-1][1])

        self.assertEqual(pull(False)[1].uuid, 0)
        req, ready = pull(True)
        self.assertGreater(ready.uuid, 0)
        self.assertEqual(len(ready.stage_slots), 2)
        key = channel.stage_prefix_req_id(5, 0)
        self.assertEqual(
            self.native.registrations[key], (ready.uuid, ready.stage_slots)
        )
        for which, ids in [
            ((False, True), [71, 72]),
            ((True, False), [80]),
            ((True, True), [80]),
        ]:
            self.assertEqual(
                next(iter(transfers[which].registrations.values()))[1], ids
            )
        channel.withdraw_host_reads([key])
        self.assertIn(key, pool._leases)
        self.native.complete("sent")
        channel.drain_host_reads()
        self.assertNotIn(key, pool._leases)
        # The queue may release the offer while a restore is running.
        offer = channel._stage_offers[5]
        slots = pool.materialize(key, [71, 72])
        channel.release_prefix_offer(5)
        channel._reply_compressed(key, pool, slots, req, offer)
        self.assertEqual(PrefixReady.from_frames(sent_frames(mgr)[-1][1]).uuid, 0)
        self.assertNotIn(key, pool._leases)

    def test_prefill_remaps_only_full_reads(self):
        fake = MagicMock()
        ctx = SimpleNamespace(
            channel=fake, host_pool=FakeHostPool(32), swa_host_pool=FakeHostPool(32)
        )
        ops = SimpleNamespace(_ctx=ctx, _draft_pool=object(), _draft_swa_pool=object())
        pull = SimpleNamespace(
            blocks=[71, 72],
            swa_blocks=[80],
            indices=[1, 2],
            swa_indices=[3],
            read_ids=[],
        )
        ready = SimpleNamespace(
            has_window=True,
            uuid=1,
            swa_uuid=2,
            endpoint="a",
            swa_endpoint="b",
            draft_endpoint="c",
            draft_swa_endpoint="d",
        )
        for slots in ([0], [1, 1], [-1, 0]):
            ready.stage_slots = slots
            self.assertFalse(StageRecallOps._start_reads(ops, 5, pull, ready))
        fake.start_host_read.assert_not_called()
        ready.stage_slots = [3, 0]
        self.assertTrue(StageRecallOps._start_reads(ops, 5, pull, ready))
        self.assertEqual(
            [c.args[3] for c in fake.start_host_read.call_args_list],
            [[3, 0], [80], [71, 72], [80]],
        )
