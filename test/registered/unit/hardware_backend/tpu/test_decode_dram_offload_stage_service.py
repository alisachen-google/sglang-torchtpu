"""A stage-zero choice follows the same release message as transfer votes."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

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


if __name__ == "__main__":
    unittest.main()
