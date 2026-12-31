"""The offload's step inside the pipeline's release consensus
(dram_offload_hooks._get_prefill_transferred_ids), with the consensus as the
pipeline's transport delivers it."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.utils import process_group
from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.disaggregation.decode_dram_offload import dram_offload_hooks as hooks
from sglang_tpu.disaggregation.decode_dram_offload.stage_agreement import MARK, Verdict

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _received_empty():
    """What a later stage gets when stage zero sends an empty consensus."""
    with patch.object(process_group.dist, "irecv", return_value=MagicMock()):
        return process_group.point_to_point_pyobj([], rank=1, src=0, dst=1)


class TestOwnedRooms(unittest.TestCase):
    """The decode's queues as DecodeTransferQueue builds them: request lists
    over its own entries."""

    def test_rooms_come_from_the_queues_requests(self):
        from sglang.srt.managers.scheduler_components.request_list import (
            IndexedReqList,
            ListKind,
        )

        def req(room):
            return SimpleNamespace(bootstrap_room=room, owner_list=None, rid=str(room))

        receiving = IndexedReqList(ListKind.PD_RECEIVING, req_of=lambda x: x.req)
        releasing = IndexedReqList(ListKind.PD_RELEASING, req_of=lambda x: x[0].req)
        receiving._join([SimpleNamespace(req=req(7)), SimpleNamespace(req=req(8))])
        releasing._join([(SimpleNamespace(req=req(9)), 0.0, 1.0, 3, 8)])
        queue = SimpleNamespace(queue=receiving, _deferred_releases=releasing)
        self.assertEqual(hooks._owned_rooms(queue), {7, 8, 9})

    def test_an_offer_closes_when_its_request_left_both_lists(self):
        """The stage offerer over the real lists: an offer stays open while
        its request is being received or released, and closes once after."""
        from sglang.srt.managers.scheduler_components.request_list import (
            IndexedReqList,
            ListKind,
        )
        from sglang_tpu.disaggregation.decode_dram_offload.decode_stage_branches import (
            DecodeStageBranchOfferer,
        )

        req = SimpleNamespace(bootstrap_room=7, owner_list=None, rid="7")
        entry = SimpleNamespace(req=req)
        receiving = IndexedReqList(ListKind.PD_RECEIVING, req_of=lambda x: x.req)
        releasing = IndexedReqList(ListKind.PD_RELEASING, req_of=lambda x: x[0].req)
        queue = SimpleNamespace(queue=receiving, _deferred_releases=releasing)
        channel = MagicMock()
        offerer = DecodeStageBranchOfferer(
            channel=channel,
            lockstep=MagicMock(),
            receiver=MagicMock(),
            owned_rooms=lambda: hooks._owned_rooms(queue),
        )
        offerer.offers[7] = object()

        receiving._join([entry])
        offerer.close_departed_offers()
        receiving._leave([req])
        releasing._join([(entry, 0.0, 1.0, 3, 8)])
        offerer.close_departed_offers()
        channel.release_prefix_offer.assert_not_called()

        releasing._leave([req])
        offerer.close_departed_offers()
        offerer.close_departed_offers()
        channel.release_prefix_offer.assert_called_once_with(7)


class TestReleaseConsensusStep(unittest.TestCase):
    def _step(self, received, *, decides=False, verdict=None, wave=False):
        extension = hooks.PipelinePrefillOffloadExtension(
            workers=MagicMock(**{"counters.return_value": {}}),
            push=SimpleNamespace(stats={}, _tracer=MagicMock()),
            recall=SimpleNamespace(
                stats={}, _byte_check=None, publish_settled_rooms=MagicMock()
            ),
            ballot=MagicMock(decides=decides, **{"decide.return_value": verdict or {}}),
        )
        scheduler = SimpleNamespace(
            tree_cache=None,
            _pp_wave=object() if wave else None,
            disagg_prefill_bootstrap_queue=SimpleNamespace(queue=[]),
        )
        with patch.object(hooks, "_extension", return_value=extension):
            out = hooks._get_prefill_transferred_ids(lambda _: received, scheduler)
            if wave:
                # The scheduler sends this dict to the next stage here.
                extension.workers.apply.assert_not_called()
            else:
                extension.workers.apply.assert_called_once()

            def release(owner, rids_to_check):
                self.assertIs(owner, scheduler)
                self.assertIs(rids_to_check, out)
                extension.workers.apply.assert_called_once()
                return [7]

            self.assertEqual(
                hooks._process_prefill_transfer_queue(release, scheduler, out), [7]
            )
            extension.workers.apply.assert_called_once()
            if wave and MARK + "push?a" in out:
                extension.push._tracer.emit.assert_called_once()
        return out, extension.workers.apply.call_args.args[0]

    def test_wave_sends_agreement_before_applying_it_locally(self):
        extra = {MARK + "push?a": False}
        expected = {7: True, **extra}
        for decides in (False, True):
            with self.subTest(decides=decides):
                out, verdict = self._step(
                    {7: True} if decides else expected.copy(),
                    decides=decides,
                    verdict=extra,
                    wave=True,
                )
                self.assertEqual(out, expected)
                self.assertEqual(verdict.all_of, {"push?a"})

    def test_wave_still_applies_a_round_with_no_release(self):
        self.assertEqual(self._step([], wave=True), ({}, Verdict()))

    def test_poll_without_consensus_or_offload_passes_through(self):
        owner = SimpleNamespace(_pp_wave=object(), tree_cache=None)
        release = MagicMock(return_value=[2])
        with patch.object(hooks, "_extension", return_value=None) as lookup:
            self.assertEqual(hooks._process_prefill_transfer_queue(release, owner), [2])
            lookup.assert_not_called()
            held = {1: False}
            self.assertEqual(
                hooks._process_prefill_transfer_queue(
                    release, owner, rids_to_check=held
                ),
                [2],
            )
            release.assert_called_with(owner, held)

    def test_a_later_stage_takes_an_empty_consensus(self):
        received = _received_empty()
        self.assertEqual(received, [])
        out, verdict = self._step(received)
        self.assertEqual((out, verdict), ({}, Verdict()))

    def test_a_verdict_and_a_release_pass_on_together(self):
        out, verdict = self._step({7: True, MARK + "push?a": False})
        self.assertEqual(out, {7: True, MARK + "push?a": False})
        self.assertEqual(verdict.all_of, {"push?a"})

    def test_stage_zero_adds_its_verdict_to_an_empty_consensus(self):
        out, verdict = self._step({}, decides=True, verdict={MARK + "push?a": False})
        self.assertEqual(out, {MARK + "push?a": False})
        self.assertEqual(verdict.all_of, {"push?a"})


if __name__ == "__main__":
    unittest.main()
