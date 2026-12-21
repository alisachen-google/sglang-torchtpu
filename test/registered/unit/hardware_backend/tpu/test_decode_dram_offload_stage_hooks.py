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
