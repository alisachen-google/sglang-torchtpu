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
    def _step(self, received, *, decides=False, verdict=None):
        extension = hooks.PipelinePrefillOffloadExtension(
            workers=MagicMock(**{"counters.return_value": {}}),
            push=SimpleNamespace(stats={}),
            recall=SimpleNamespace(
                stats={}, _byte_check=None, publish_settled_rooms=MagicMock()
            ),
            ballot=MagicMock(decides=decides, **{"decide.return_value": verdict or {}}),
        )
        scheduler = SimpleNamespace(
            tree_cache=None,
            disagg_prefill_bootstrap_queue=SimpleNamespace(queue=[]),
        )
        with patch.object(hooks, "_extension", return_value=extension):
            out = hooks._get_prefill_transferred_ids(lambda _: received, scheduler)
        return out, extension.workers.apply.call_args.args[0]

    def test_publish_newly_settled_recall_before_the_next_bootstrap_poll(self):
        # Room 7 settles in this verdict, 8 still needs a read. A previously
        # settled room (9) also needs the regular check for a late decode.
        settled = {9}
        published = []

        def apply(verdict):
            if "recall!7" in verdict.all_of:
                settled.add(7)

        def publish(rooms):
            published.extend(room for room in rooms if room in settled)

        extension = hooks.PipelinePrefillOffloadExtension(
            workers=MagicMock(apply=apply, **{"counters.return_value": {}}),
            push=SimpleNamespace(stats={}),
            recall=SimpleNamespace(
                stats={}, _byte_check=None, publish_settled_rooms=publish
            ),
            ballot=MagicMock(decides=False),
        )
        queue = [SimpleNamespace(bootstrap_room=r) for r in (7, 8, 9)]
        scheduler = SimpleNamespace(
            tree_cache=None,
            disagg_prefill_bootstrap_queue=SimpleNamespace(queue=queue),
        )
        consensus = {MARK + "recall!7": False}
        with patch.object(hooks, "_extension", return_value=extension):
            out = hooks._get_prefill_transferred_ids(lambda _: consensus, scheduler)
        self.assertEqual(out, consensus)
        self.assertEqual(published, [7, 9])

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
