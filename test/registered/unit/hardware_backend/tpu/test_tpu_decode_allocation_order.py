"""Exercise the actual overlap loop and KV fence with CPU-only queues."""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from sglang.srt.disaggregation import decode
from sglang.test.ci.ci_register import register_cpu_ci

from sglang_tpu.kv_free_fence import KVFreeFence

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestDecodeAllocationOrder(unittest.TestCase):
    def run_steps(
        self,
        *,
        steps=1,
        interval=1,
        idle=False,
        pressure=False,
        host=1.0,
        blocked=False,
        tpu=True,
        nv=False,
        backend="tpu-sync",
        pp=1,
        hisparse=False,
        paused=False,
        fenced=True,
    ):
        log = []
        s = decode.SchedulerDisaggregationDecodeMixin()
        record = lambda name: lambda *args, **kwargs: log.append(name)
        fence = KVFreeFence(synchronize_device=record("sync")) if fenced else None
        s.kv_free_fence = fence
        s.pause_state = NS(paused=paused)
        s.gracefully_exit = False
        s.tree_cache = NS(linker=None)
        s.waiting_queue = []
        s.chunked_req = None
        s.enable_decode_hicache = True
        s.tree_cache.check_hicache_events = record("hicache")
        s.scheduler_stage_metrics = None
        s.enable_hisparse = hisparse
        s.enable_overlap = True
        s.hisparse_coordinator = Mock()
        s.polling_interval = interval
        s.polling_count = 0
        s.increment_scheduler_iterations = record("tick")

        def intake():
            if log.count("tick") == steps:
                s.gracefully_exit = True

        s.ingest_requests = intake
        s._record_scheduler_state_for_paused_engine = record("paused")

        def allocate(dst):
            self.assertIs(dst, s.disagg_decode_transfer_queue.queue)
            log.append("alloc")
            if pressure:
                fence.after_in_flight(record("reusable"))
                fence.wait_for_in_flight()

        s.disagg_decode_prealloc_queue = NS(
            retracted_queue=[object()] if blocked else [],
            publish_pending_destinations=record("dest"),
            move_resumed=record("resume"),
            prefetch_prefill_dp_rank_queries=record("prefetch"),
            move_preallocated=allocate,
        )

        def receive(dst):
            log.append("receive")
            return []

        s.disagg_decode_transfer_queue = NS(
            queue=[],
            resolve_deferred_releases=record("release"),
            publish_pending_metadata=record("meta"),
            move_transferred=receive,
        )
        s.should_process_last_batch_early = lambda _: False
        s.running_batch = Mock()
        s.running_batch.batch_size.return_value = 2
        s.get_next_disagg_decode_batch_to_run = lambda running_batch: NS(
            running_batch=running_batch, batch_to_run=None if idle else Mock()
        )
        s.ngram_embedding_manager = NS(prepare_for_forward=lambda batch, **kw: batch)
        s._flush_staging_scatters = record("stage")
        s._apply_war_barrier = record("barrier")

        def launch(batch):
            log.append("launch")
            return NS(copy_done=NS(query=lambda: False, synchronize=record("done")))

        s.run_batch = launch
        s.launch_batch_sample_if_needed = record("sample")
        s.on_idle = record("idle")
        s.invariant_checker = NS(run=record("check"))

        def finish(batch, result):
            log.append("finish")
            if fence is not None:
                fence.on_forward_done(result)

        s.process_batch_result = finish
        settings = NS(
            disaggregation_transfer_backend=backend,
            disaggregation_decode_enable_offload_kvcache=False,
            disaggregation_decode_host_receive_threshold=host,
        )
        with (
            patch.object(decode, "_is_tpu", tpu),
            patch.object(decode, "get_disagg", return_value=settings),
            patch.object(decode, "get_parallel", return_value=NS(pp_size=pp)),
            patch.object(
                decode.envs.SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION,
                "get",
                return_value=nv,
            ),
            patch.object(
                decode.envs.SGLANG_ENABLE_NV_MEGA_PDDEC_RUNTIME_OPTIMIZATION,
                "get",
                return_value=True,
            ),
        ):
            s.event_loop_overlap_disagg_decode()
        return log

    def test_forward_and_barrier_precede_allocation(self):
        events = self.run_steps()
        self.assertLess(events.index("receive"), events.index("launch"))
        self.assertLess(events.index("barrier"), events.index("alloc"))
        self.assertEqual(events.count("alloc"), 1)
        self.assertNotIn("sync", events)

    def test_legacy_backend_matches_resolved_backend(self):
        self.assertEqual(self.run_steps(backend="raiden"), self.run_steps())

    def test_pressure_sync_includes_the_new_forward(self):
        events = self.run_steps(pressure=True)
        self.assertLess(events.index("launch"), events.index("alloc"))
        self.assertEqual(
            events[events.index("alloc") :][:3], ["alloc", "sync", "reusable"]
        )

    def test_idle_still_admits(self):
        events = self.run_steps(idle=True)
        self.assertNotIn("launch", events)
        self.assertEqual(events.count("alloc"), 1)
        self.assertLess(events.index("alloc"), events.index("idle"))

    def test_polling_and_old_result_order(self):
        events = self.run_steps(steps=4, interval=4)
        self.assertEqual(events.count("alloc"), 1)
        self.assertEqual(events.count("receive"), 1)
        self.assertEqual(events.count("finish"), 3)
        last = events[-1 - events[::-1].index("tick") :]
        self.assertLess(last.index("launch"), last.index("alloc"))
        self.assertLess(last.index("alloc"), last.index("finish"))

    def test_retraction_and_pause(self):
        events = self.run_steps(blocked=True)
        self.assertNotIn("alloc", events)
        self.assertIn("receive", events)
        paused = self.run_steps(paused=True)
        self.assertNotIn("alloc", paused)
        self.assertNotIn("launch", paused)

    def test_existing_admission_modes(self):
        for updates in (
            {"host": 0.5},
            {"tpu": False},
            {"hisparse": True},
            {"backend": "fake"},
            {"backend": "custom"},
            {"pp": 2},
            {"fenced": False},
        ):
            with self.subTest(**updates):
                events = self.run_steps(**updates)
                self.assertEqual(events.count("alloc"), 1)
                self.assertLess(events.index("alloc"), events.index("launch"))

    def test_existing_gpu_overlap_order(self):
        events = self.run_steps(tpu=False, nv=True)
        self.assertLess(events.index("launch"), events.index("alloc"))
        self.assertLess(events.index("alloc"), events.index("barrier"))


if __name__ == "__main__":
    unittest.main()
