"""A retracted decode request must not stop the transfer queue from being polled."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from parameterized import parameterized

from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestRetractionDefersOnlyNewAdmissions(CustomTestCase):
    def test_transferred_rows_join_while_new_rows_wait(self):
        for threshold in (0.0, 0.5):
            with (
                self.subTest(host_receive_threshold=threshold),
                get_context().override_server_args(
                    disaggregation_decode_host_receive_threshold=threshold
                ),
            ):
                transferred = SimpleNamespace(rid="transferred")
                retracted = SimpleNamespace(rid="retracted")
                prealloc_queue = SimpleNamespace(
                    retracted_queue=[retracted],
                    move_resumed=lambda dst: [],
                    move_preallocated=Mock(return_value=([], [])),
                    publish_pending_destinations=Mock(),
                )
                arrivals = [[transferred], []]

                def move_transferred(dst):
                    reqs = arrivals.pop(0)
                    dst.extend(reqs)
                    return reqs

                scheduler = Scheduler.__new__(Scheduler)
                scheduler.scheduler_stage_metrics = None
                scheduler.enable_decode_hicache = False
                scheduler.enable_hisparse = False
                scheduler.tree_cache = SimpleNamespace(linker=None)
                scheduler.waiting_queue = []
                scheduler.disagg_decode_prealloc_queue = prealloc_queue
                transfer_queue = SimpleNamespace(
                    queue=[],
                    resolve_deferred_releases=Mock(),
                    publish_pending_metadata=Mock(),
                    move_transferred=move_transferred,
                )
                scheduler.disagg_decode_transfer_queue = transfer_queue

                scheduler.process_decode_queue()
                self.assertEqual(scheduler.waiting_queue, [transferred])
                prealloc_queue.move_preallocated.assert_not_called()

                # The retracted request now fits. Resume drains retracted_queue
                # inside the call, so admissions reopen in this same iteration.
                def move_resumed(dst):
                    resumed = [prealloc_queue.retracted_queue.pop()]
                    dst.extend(resumed)
                    return resumed

                prealloc_queue.move_resumed = move_resumed
                scheduler.process_decode_queue()
                self.assertEqual(scheduler.waiting_queue, [transferred, retracted])
                prealloc_queue.move_preallocated.assert_called_once_with(
                    transfer_queue.queue
                )


class TestDecodePollingInterval(CustomTestCase):
    @staticmethod
    def scheduler():
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.scheduler_stage_metrics = None
        scheduler.enable_decode_hicache = False
        scheduler.enable_hisparse = False
        scheduler.tree_cache = SimpleNamespace(linker=None)
        scheduler.waiting_queue = []
        scheduler.disagg_decode_prealloc_queue = SimpleNamespace(
            retracted_queue=[],
            publish_pending_destinations=Mock(),
            move_resumed=Mock(return_value=[]),
            move_preallocated=Mock(),
        )
        scheduler.disagg_decode_transfer_queue = SimpleNamespace(
            queue=[object()],
            resolve_deferred_releases=Mock(),
            publish_pending_metadata=Mock(),
            move_transferred=Mock(return_value=[]),
        )
        return scheduler

    @parameterized.expand([(1,), (2,), (4,)])
    def test_publications_and_release_checks_run_between_polls(self, interval):
        with get_context().override_server_args(
            disaggregation_decode_polling_interval=interval,
            disaggregation_decode_host_receive_threshold=1.0,
        ):
            scheduler = self.scheduler()
            pre = scheduler.disagg_decode_prealloc_queue
            transfers = scheduler.disagg_decode_transfer_queue
            # One ordinary admission, one deferred admission. Check the
            # intermediate iterations as well as both interval boundaries.
            for step in range(1, 2 * interval + 1):
                deferred = scheduler.process_decode_queue(
                    defer_prealloc=step > interval
                )
                self.assertEqual(deferred, step == 2 * interval)
                self.assertEqual(pre.move_resumed.call_count, step)
                self.assertEqual(pre.publish_pending_destinations.call_count, step)
                self.assertEqual(transfers.resolve_deferred_releases.call_count, step)
                self.assertEqual(transfers.publish_pending_metadata.call_count, step)
                self.assertEqual(
                    transfers.move_transferred.call_count, step // interval
                )
                self.assertEqual(
                    pre.move_preallocated.call_count, int(step >= interval)
                )
            pre.move_preallocated.assert_called_once_with(transfers.queue)

    def test_retraction_does_not_restart_the_poll_counter(self):
        with get_context().override_server_args(
            disaggregation_decode_polling_interval=2,
            disaggregation_decode_host_receive_threshold=1.0,
        ):
            scheduler = self.scheduler()
            pre = scheduler.disagg_decode_prealloc_queue
            transfers = scheduler.disagg_decode_transfer_queue
            scheduler.process_decode_queue()
            pre.retracted_queue.append(object())
            scheduler.process_decode_queue()
            transfers.move_transferred.assert_called_once_with(scheduler.waiting_queue)
            pre.move_preallocated.assert_not_called()
            pre.retracted_queue.clear()
            scheduler.process_decode_queue()
            pre.move_preallocated.assert_not_called()
            scheduler.process_decode_queue()
            pre.move_preallocated.assert_called_once_with(transfers.queue)
            self.assertEqual(transfers.move_transferred.call_count, 2)


if __name__ == "__main__":
    unittest.main()
