"""The decode trace separates the transfer queue from the admission queue."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from sglang.srt.constants import HEALTH_CHECK_RID_PREFIX
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.observability.req_time_stats import (
    SchedulerReqTimeStats,
    convert_time_to_realtime_ns,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

from sglang_tpu.disaggregation.decode_dram_offload import dram_offload_hooks as hooks

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def request(room, enqueued, admitted):
    clocks = SchedulerReqTimeStats(disagg_mode=DisaggregationMode.DECODE)
    clocks.set_decode_transfer_queue_entry_time(ts=10)
    clocks.set_wait_queue_entry_time(ts=enqueued)
    clocks.set_forward_entry_time(ts=admitted)
    return SimpleNamespace(
        rid="user",
        bootstrap_room=room,
        arrival_seq=room,
        origin_input_ids=range(37),
        time_stats=clocks,
    )


class TestDecodeJoinClock(CustomTestCase):
    def setUp(self):
        self.trace = Mock()
        self.decode = hooks.DecodeDramOffloadExtension(
            landing=None, source=None, tracer=self.trace
        )
        self.scheduler = SimpleNamespace(tree_cache=object(), waiting_queue=[None] * 4)
        self.running = SimpleNamespace(reqs=[None] * 2)

    def invoke(self, result, **kwargs):
        upstream = Mock(return_value=result)
        with patch.object(hooks, "_extension", return_value=self.decode):
            observed = hooks._trace_prebuilt_batch(
                upstream, self.scheduler, self.running, **kwargs
            )
        upstream.assert_called_once_with(self.scheduler, self.running, **kwargs)
        self.assertIs(result, observed)

    def test_two_admissions_use_one_forward_clock_and_separate_transfer_clocks(self):
        a, b = request(1, 11.25, 12), request(2, 12, 12)
        batch = SimpleNamespace(reqs=[b, a])
        self.invoke(batch)
        self.assertEqual(batch.reqs, [b, a])
        common = dict(
            join_ns=convert_time_to_realtime_ns(12),
            running=2,
            admitted=2,
            waiting=4,
            prompt=37,
        )
        self.assertEqual(
            self.trace.emit.call_args_list,
            [
                call(
                    "decode_join",
                    room=2,
                    arrival=2,
                    transfer_us=2000000,
                    wait_us=0,
                    **common,
                ),
                call(
                    "decode_join",
                    room=1,
                    arrival=1,
                    transfer_us=1250000,
                    wait_us=750000,
                    **common,
                ),
            ],
        )

    def test_skip_incomplete_clocks_probes_and_retractions(self):
        missing, invalid, probe, resumed = [request(i, 11, 12) for i in range(4)]
        missing.time_stats.decode_transfer_queue_entry_time = 0
        invalid.time_stats.wait_queue_entry_time = 13
        probe.rid = HEALTH_CHECK_RID_PREFIX + "test"
        resumed.time_stats.last_forward_entry_time = 16
        self.invoke(
            SimpleNamespace(
                reqs=[missing, invalid, probe, resumed, request(None, 11, 12)]
            )
        )
        self.trace.emit.assert_not_called()

    def test_no_batch_or_probe_only(self):
        self.invoke(None)
        self.invoke(SimpleNamespace(reqs=[request(1, 11, 12)]), health_check_only=True)
        self.trace.emit.assert_not_called()

    def test_no_trace_or_extension_does_not_read_requests(self):
        for self.decode in (
            None,
            hooks.DecodeDramOffloadExtension(landing=None, source=None),
        ):
            self.invoke(SimpleNamespace(reqs=[object()]))
        self.trace.emit.assert_not_called()

    def test_only_enabled_with_the_trace(self):
        self.assertIn(
            hooks._trace_prebuilt_batch, [f for _, _, f in hooks.trace_patch_targets()]
        )
        self.assertNotIn(
            hooks._trace_prebuilt_batch, [f for _, _, f in hooks._patch_targets()]
        )


if __name__ == "__main__":
    unittest.main()
