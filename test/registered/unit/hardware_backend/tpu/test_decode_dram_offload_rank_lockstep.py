"""Cross-rank agreement on bounded decode DRAM manifests."""

import unittest
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.disaggregation.decode_dram_offload import rank_lockstep as lockstep

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestManifestAgreement(CustomTestCase):
    def check_ranks(self, rows, *, fallback=False):
        group = object()
        bounded = [sorted(keys)[: lockstep._AGREE_SLOTS] for keys in rows]
        frames = [lockstep._manifest_frame(keys) for keys in bounded]
        expected = sorted(set(bounded[0]).intersection(*bounded[1:]))
        ls = lockstep.RankLockstep(group)

        for rank, keys in enumerate(rows):
            def exchange(output, local, *, group):
                self.assertIs(group, ls._group)
                self.assertEqual(local.device.type, "cpu")
                self.assertTrue(torch.equal(local, frames[rank]))
                self.assertEqual(output.shape, (len(rows) * local.numel(),))
                output.copy_(torch.cat(frames))

            def gather(output, local, *, group):
                self.assertIs(group, ls._group)
                self.assertEqual(local, bounded[rank])
                output[:] = bounded

            with (
                patch.object(lockstep.dist, "get_world_size", return_value=len(rows)),
                patch.object(
                    lockstep.dist, "all_gather_into_tensor", side_effect=exchange
                ) as packed,
                patch.object(
                    lockstep.dist, "all_gather_object", side_effect=gather
                ) as objects,
                torch.inference_mode(),
            ):
                self.assertEqual(ls.common_to_all_ranks(keys), expected)
            packed.assert_called_once()
            self.assertEqual(objects.call_count, int(fallback))

    def test_empty_rank_finishes_for_everyone(self):
        self.check_ranks([[], []])
        self.check_ranks([[("a", 1)], [], [("a", 1), ("b", 2)]])
        self.check_ranks([[("a" * lockstep._FRAME_BYTES, 1)], []])

    def test_tuple_identity_order_and_per_rank_limit(self):
        keys = [("k", i, 2**63 - 1, 7) for i in range(lockstep._AGREE_SLOTS + 1)]
        self.check_ranks([keys[::-1], keys[1:], keys + keys[:1]])
        self.check_ranks([[keys[0]], [("k", 0, 2**63 - 2, 7)]])
        mixed = [("α", b"\x00\xff", -1, 2**64 - 1), (b"key", 7)]
        for key in mixed:
            self.check_ranks([[key, key], [key]])

    def test_any_rank_can_require_object_fallback(self):
        key = ("a", 1, 2, 3)
        for special in (
            ("b" * lockstep._FRAME_BYTES, 1),
            ("b", 2**80),
            ("b", ("nested", 1)),
            ("b", True),
        ):
            self.check_ranks([[key], [key, special], [key]], fallback=True)

    def test_local_only_uses_no_collective(self):
        keys = [("z", 2), ("a", 1), ("z", 2)]
        ls = lockstep.RankLockstep()
        self.assertEqual(ls.common_to_all_ranks(keys), sorted(keys))


if __name__ == "__main__":
    unittest.main()
