"""A stage-zero choice follows the same release message as transfer votes."""

import json
import unittest
from threading import RLock
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.managers import schedule_policy
from sglang.srt.managers.schedule_policy import CacheAgnosticPolicy, longest_prompt_key
from sglang.test.ci.ci_register import register_cpu_ci

from sglang_tpu.disaggregation.decode_dram_offload import dram_offload_hooks as hooks
from sglang_tpu.disaggregation.decode_dram_offload.stage_agreement import MARK, Verdict
from sglang_tpu.disaggregation.decode_dram_offload.stage_service import (
    DecodeService,
    apply,
    receive,
)
from sglang_tpu.disaggregation.raiden.dram_offload_channel import DramOffloadChannel

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


def request(seq, peer, length=64):
    return SimpleNamespace(
        rid=str(seq),
        arrival_seq=seq,
        origin_input_ids=range(length),
        _pd_victim_decode_peer=(4, {0: peer}) if peer else None,
    )


def key(req):
    return not req.rid.startswith("HEALTH_CHECK"), req.arrival_seq * 10 - len(
        req.origin_input_ids
    )


class TestService(unittest.TestCase):
    def setUp(self):
        self.service = DecodeService(2)
        self.q = [request(2, "left"), request(3, "left"), request(4, "right")]
        for i in range(4):
            r = request(i, "left")
            self.service.bootstrap(r)
            self.service.checkpoint(r)
            self.service.checkpoint(r)
            self.service.bootstrap(request(8 + i, "right"))

    def choose(self, age=10):
        msg = self.service.propose(self.q, key, age)
        return receive({msg: False}) if msg else None

    def test_moves_only_one_and_keeps_lpf_within_peer(self):
        self.q.extend([request(5, "right"), request(6, "right", 90)])
        pair = self.choose()
        self.assertEqual(pair, (2, 6))
        self.assertTrue(apply(self.q, pair))
        self.assertEqual([r.arrival_seq for r in self.q], [6, 2, 3, 4, 5])

    def test_no_override_of_strict_lpf_or_probes(self):
        self.assertIsNone(self.choose(0))
        self.q[0].rid = "HEALTH_CHECK_1"
        self.assertIsNone(self.choose())

    def test_age_bound_at_exact_boundary(self):
        self.q[-1].arrival_seq = 10
        self.assertEqual(self.choose(), (2, 10))
        self.q[-1].arrival_seq += 1
        self.assertIsNone(self.choose())

    def test_already_favored_no_change(self):
        self.q[-1] = request(1, "right")
        self.assertIsNone(self.choose())

    def test_do_not_group_missing_peer_or_other_rank(self):
        self.q[0]._pd_victim_decode_peer = (4, {1: "left"})
        self.assertIsNone(self.choose())
        self.q[0] = request(2, "left")
        self.q[-1] = request(4, None)
        self.assertIsNone(self.choose())

    def test_unknown_peer_and_neutral_peer_are_not_promoted(self):
        self.q[-1] = request(4, "other")
        self.assertIsNone(self.choose())
        self.q[-1].arrival_seq = None
        self.q[-1]._pd_victim_decode_peer = (1, {0: "right"})
        self.assertIsNone(
            self.service.propose(self.q, lambda r: (True, r.arrival_seq or 100), 10)
        )

    def test_no_adjustment_during_startup_or_after_reset(self):
        self.service.reset()
        self.assertIsNone(self.choose())
        self.service.bootstrap(self.q[0])
        self.service.checkpoint(self.q[0])
        self.service.checkpoint(self.q[0])
        self.assertEqual(list(self.service.starts), ["left"])
        self.assertIsNone(self.choose())

    def test_repeated_checkpoint_and_rolling_history(self):
        self.service.reset()
        for i in range(30):
            r = request(i, str(i))
            self.service.bootstrap(r)
            for _ in range(9):
                self.service.checkpoint(r)
        self.assertEqual(list(self.service.starts), ["26", "27", "28", "29"])
        self.assertEqual(list(self.service.boots), list(self.service.starts))
        self.assertIsNone(self.choose())

    def test_aborted_choice_or_head_cannot_reorder_another_request(self):
        pair = self.choose()
        for q in (self.q[1:], self.q[:-1], [], self.q[:1]):
            before = list(q)
            self.assertFalse(apply(q, pair))
            self.assertEqual(q, before)

    def test_decision_crosses_stages_once_without_using_their_local_peers(self):
        cfg = SimpleNamespace(lpf_yield_tokens_per_arrival=10)
        msg = {7: True, MARK + "push?a": False}
        for rank in range(8):
            policy = SimpleNamespace(policy=CacheAgnosticPolicy.LPF)
            q = [
                request(i, p if not rank else None)
                for i, p in enumerate(("left", "left", "right"), 2)
            ]
            scheduler = SimpleNamespace(policy=policy, waiting_queue=q)
            ext = SimpleNamespace(service=None if rank else self.service)

            def sorted_order(policy):
                return sorted(q, key=longest_prompt_key)

            with (
                patch.object(schedule_policy, "get_schedule", return_value=cfg),
                patch("sglang.srt.runtime_context.get_schedule", return_value=cfg),
            ):
                hooks._choose_prefill_head(scheduler, ext, msg)
                self.assertEqual(receive(msg), (2, 4))
                self.assertEqual(Verdict.of(msg).all_of, {"push?a"})
                self.assertTrue(msg[7])
                self.assertEqual(hooks._calc_priority(sorted_order, policy)[0], q[2])
                self.assertEqual(hooks._calc_priority(sorted_order, policy)[0], q[0])
                hooks._choose_prefill_head(scheduler, ext, msg)
                hooks._choose_prefill_head(scheduler, SimpleNamespace(service=None), {})
                self.assertEqual(hooks._calc_priority(sorted_order, policy)[0], q[0])

    def test_another_policy_never_sets_the_slot(self):
        policy = SimpleNamespace(policy=CacheAgnosticPolicy.FCFS)
        sch = SimpleNamespace(policy=policy, waiting_queue=self.q)
        hooks._choose_prefill_head(sch, SimpleNamespace(service=self.service), {})
        self.assertFalse(hasattr(policy, "_pd_lpf_order"))
        self.assertIs(hooks._calc_priority(lambda _: self.q, policy), self.q)


class TestQueueReports(unittest.TestCase):
    def setUp(self):
        self.mgr = SimpleNamespace(_state_lock=RLock(), _aborted=set(), attn_tp_rank=0)
        self.d = self.mgr.dram_offload_channel = DramOffloadChannel(self.mgr)
        self.p = DramOffloadChannel(
            SimpleNamespace(_state_lock=RLock(), _aborted=set())
        )
        self.s = SimpleNamespace(
            enable_priority_scheduling=False,
            req_to_token_pool=SimpleNamespace(size=3),
            max_running_requests=4,
            running_batch=SimpleNamespace(batch_size=lambda: 2),
            waiting_queue=[],
        )
        self.queue = SimpleNamespace(scheduler=self.s, kv_manager=self.mgr)

    def report(self, room=1, threshold=1.0):
        cfg = SimpleNamespace(disaggregation_decode_host_receive_threshold=threshold)
        with patch("sglang.srt.runtime_context.get_disagg", return_value=cfg):
            hooks._report_decode_queue(self.queue, room)
        return self.d.pipeline_consumer_fields(room)

    def wire(self, fields, room=1, rank=0):
        payload = dict(fields, attn_tp_rank=rank, attn_tp_size=2)
        self.p.on_pipeline_request(room, "peer", json.loads(json.dumps(payload)))

    def test_report_without_prefix_and_preserve_offered_pages(self):
        before = self.d.pipeline_consumer_fields(1)
        fields = self.report()
        self.assertEqual(fields, {**before, "decode_queue_margin": -1})
        self.wire(fields)
        self.assertEqual(self.p.decode_queue_margin(1), -1)
        self.s.waiting_queue = [1, 2, 3]
        self.s.req_to_token_pool.size = 8
        self.d.offer_stage_prefix(2, [1, 3], [5])
        self.assertEqual(
            self.report(2),
            dict(
                kv_offload=True, offer=[1, 3], offer_window=[5], decode_queue_margin=1
            ),
        )

    def test_legacy_fields_nonzero_rank_and_room_cleanup(self):
        legacy = self.d.pipeline_consumer_fields(1)
        self.wire(legacy)
        self.assertIsNone(self.p.decode_queue_margin(1))
        self.wire(self.report())
        self.wire(dict(decode_queue_margin=6), rank=1)
        self.assertEqual(self.p.decode_queue_margin(1), -1)
        for ch in (self.d, self.p):
            with ch._lock:
                ch.forget_room_locked(1)
            self.assertIsNone(ch.decode_queue_margin(1))
        self.assertEqual(legacy, self.d.pipeline_consumer_fields(1))
        for invalid in (None, True, [], 2.5, "-1"):
            self.wire(dict(decode_queue_margin=invalid))
            self.assertIsNone(self.p.decode_queue_margin(1))

    def test_do_not_resurrect_aborted_reports(self):
        self.mgr._aborted.add(1)
        self.assertNotIn("decode_queue_margin", self.report())
        self.p._mgr._aborted.add(1)
        self.wire(dict(decode_queue_margin=-2))
        self.assertIsNone(self.p.decode_queue_margin(1))

    def test_skip_staged_prioritized_and_other_ranks(self):
        k = "decode_queue_margin"
        self.assertNotIn(k, self.report(threshold=0.5))
        self.s.enable_priority_scheduling = True
        self.assertNotIn(k, self.report())
        self.s.enable_priority_scheduling = False
        self.mgr.attn_tp_rank = 1
        self.assertNotIn(k, self.report())
        self.mgr.attn_tp_rank = 0
        self.s.max_running_requests = 0
        self.assertNotIn(k, self.report())

    def test_reads_the_committed_room_on_stage_zero_only(self):
        self.wire(self.report())
        req = request(1, "peer")
        req.bootstrap_room = 1
        srv = DecodeService(2)
        extension = SimpleNamespace(
            service=srv, recall=MagicMock(recalled=set()), push=MagicMock()
        )
        extension.push._ctx.channel = self.p
        queue = SimpleNamespace(queue=[], scheduler=SimpleNamespace(waiting_queue=[]))

        def upstream(_):
            return [req]

        self.assertEqual(
            hooks._move_bootstrapped_on_a_stage(upstream, queue, extension), [req]
        )
        self.assertEqual(dict(srv.reports), {"peer": -1})
        extension.push._tracer.emit.assert_called_once_with(
            "decode_queue_report", room=1, margin=-1
        )
        extension.service = None
        with patch.object(self.p, "decode_queue_margin") as get:
            hooks._move_bootstrapped_on_a_stage(upstream, queue, extension)
            get.assert_not_called()


class TestServiceReports(unittest.TestCase):
    def setUp(self):
        self.q = [request(1, "a"), request(2, "b")]
        self.service = DecodeService(2)
        for i in range(4):
            r = request(10 + i, "a" if i % 2 == 0 else "b")
            self.service.bootstrap(r, 0)
            self.service.checkpoint(r)

    def choose(self):
        msg = self.service.propose(self.q, key, 10)
        return receive({msg: False}) if msg else None

    def test_signal_can_break_even_service_history_without_losing_age_bound(self):
        self.assertIsNone(self.choose())
        self.service.bootstrap(request(21, "a"), 0)
        self.service.bootstrap(request(22, "b"), -1)
        self.assertEqual(self.choose(), (1, 2))
        self.q[1].arrival_seq = 10
        self.assertIsNone(self.choose())
        self.q[1].arrival_seq = 2
        self.q[0].rid = "HEALTH_CHECK_1"
        self.assertIsNone(self.choose())

    def test_first_checkpoint_updates_one_peer_until_its_next_report(self):
        first = request(31, "a")
        self.service.bootstrap(first, 0)
        self.service.bootstrap(request(32, "b"), 0)
        self.assertIsNone(self.choose())
        self.service.checkpoint(first)
        self.assertEqual(self.choose(), (1, 2))
        self.service.bootstrap(request(33, "a"), 0)
        self.service.checkpoint(first)  # Later chunk of the same request.
        self.assertIsNone(self.choose())

    def test_one_start_does_not_cancel_a_confirmed_empty_row(self):
        a = request(31, "b")
        b = request(32, "b")
        self.service.bootstrap(a, -1)
        self.service.bootstrap(b, -1)
        self.service.bootstrap(request(33, "a"), 0)
        self.service.checkpoint(a)
        self.service.checkpoint(a)
        self.assertEqual(self.choose(), (1, 2))
        self.service.checkpoint(b)
        self.assertIsNone(self.choose())
        self.assertEqual(dict(self.service.reports), {"a": 0, "b": -1})

    def test_late_checkpoint_cannot_restore_an_expired_report(self):
        first = request(31, "old")
        self.service.bootstrap(first, 1)
        for i in range(4):
            self.service.bootstrap(request(32 + i, "new"), 0)
        self.service.checkpoint(first)
        self.assertEqual(self.service._supply, {"new": 0})
        self.service.bootstrap(request(36, "new"))
        self.assertFalse(self.service._supply)
        self.service.bootstrap(request(37, "third"), 1)
        self.service.reset()
        self.assertFalse(self.service._supply)

    def test_repeated_peer_expires_only_after_its_last_report(self):
        self.service.bootstrap(request(30, "a"), 0)
        old = request(31, "a")
        self.service.bootstrap(old, 0)
        for i in range(3):
            self.service.bootstrap(request(32 + i, "b"), 0)
        self.service.checkpoint(old)
        self.assertEqual(self.choose(), (1, 2))
        self.q[1].arrival_seq = 10
        self.assertIsNone(self.choose())

    def test_replace_missing_and_expired_reports(self):
        for peer, v in (("a", 1), ("b", 0)):
            self.service.bootstrap(request(21, peer), v)
        self.assertEqual(self.choose(), (1, 2))
        # Keep the fallback balanced to isolate replacement of the report.
        missing = request(25, "b")
        self.service.bootstrap(missing)
        self.service.checkpoint(missing)
        self.assertIsNone(dict(self.service.reports)["b"])
        self.assertIsNone(self.choose())
        for j in range(4):
            self.service.bootstrap(request(30 + j, "c"), 1)
        self.assertEqual(dict(self.service.reports), {"c": 1})
        self.assertIsNone(self.choose())
        self.service.reset()
        self.assertFalse(self.service.reports)

    def test_direct_tie_suppresses_misleading_history_and_missing_peer_falls_back(self):
        for peer in ("a", "b", "b", "b"):
            self.service.bootstrap(request(21, peer), 3)
        self.assertIsNone(self.choose())
        self.service.bootstrap(request(25, "b"))
        self.assertEqual(self.choose(), (1, 2))

    def test_pick_best_lpf_among_less_supplied_peers(self):
        for peer, v in (("a", 2), ("b", 1), ("c", -3)):
            self.service.bootstrap(request(21, peer), v)
        self.q.append(request(3, "c"))
        self.assertEqual(self.choose(), (1, 2))
        self.service.bootstrap(request(22, "b"), 2)
        self.assertEqual(self.choose(), (1, 3))


if __name__ == "__main__":
    unittest.main()
