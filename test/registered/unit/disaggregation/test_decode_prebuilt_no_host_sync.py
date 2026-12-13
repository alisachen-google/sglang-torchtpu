"""A P/D decode admits a transferred request by uploading the token the prefill
sampled for it and seeding the relay with it. That upload is queued, never
waited for, whether or not the device has pinned host memory.

A blocking pageable upload synchronizes with the device. Where it returns only
once everything queued has run (torch_tpu, sglang_tpu/host_upload.py), the
scheduler sat out the forward in flight on every admission: the arriving
requests' seed and the whole next step were issued to an idle device, and every
running request waited for them.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.disaggregation.decode_schedule_batch_mixin import (
    ScheduleBatchDisaggregationDecodeMixin,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_MIXIN = "sglang.srt.disaggregation.decode_schedule_batch_mixin"


class _Batch(ScheduleBatchDisaggregationDecodeMixin):
    """Just enough of a prebuilt ScheduleBatch for process_prebuilt."""

    def __init__(self, first_tokens, spec_info):
        self.device = torch.device("cpu")
        self.tree_cache = None
        self.reqs = [
            SimpleNamespace(
                # The prompt's last token, then the token the prefill sampled.
                output_ids=[7, token],
                swa_branching_seqlen=None,
                grammar=None,
            )
            for token in first_tokens
        ]
        self.req_pool_indices = torch.arange(1, len(first_tokens) + 1)
        self.input_ids = "unset"
        self.spec_info = None
        self.seeded = []
        self._spec_info = spec_info
        self.spec_algorithm = SimpleNamespace(build_disagg_draft_input=self._seed)

    def _seed(self, batch, last_tokens, future_map):
        self.seeded.append(last_tokens)
        return self._spec_info


def _process_prebuilt(batch, future_map):
    """Run process_prebuilt on a device without pinned host memory; return the
    non_blocking argument of every Tensor.to it issued."""
    uploads = []
    tensor_to = torch.Tensor.to

    def recording_to(tensor, *args, **kwargs):
        uploads.append(kwargs.get("non_blocking", False))
        return tensor_to(tensor, *args, **kwargs)

    with (
        patch(f"{_MIXIN}.checkpoint_kv_cache"),
        # No host staging: the first token goes to the batch's device.
        patch(
            f"{_MIXIN}.current_platform",
            SimpleNamespace(get_batch_input_device=lambda batch: None),
        ),
        patch("sglang.srt.utils.device.is_pin_memory_available", return_value=False),
        patch.object(torch.Tensor, "to", recording_to),
    ):
        batch.process_prebuilt(future_map)
    return uploads


class TestDecodePrebuiltNoHostSync(CustomTestCase):
    def test_first_token_upload_does_not_block_without_pinned_memory(self):
        spec_info = object()
        batch = _Batch([11, 22], spec_info)
        uploads = _process_prebuilt(batch, MagicMock())

        # One upload, and it is not a blocking one.
        self.assertEqual(uploads, [True])
        (seed,) = batch.seeded
        self.assertEqual(seed.dtype, torch.int64)
        self.assertEqual(seed.tolist(), [11, 22])
        self.assertIs(batch.spec_info, spec_info)

    def test_non_spec_batch_stashes_the_uploaded_token_in_the_relay(self):
        batch = _Batch([5], spec_info=None)
        future_map = MagicMock()
        uploads = _process_prebuilt(batch, future_map)

        self.assertEqual(uploads, [True])
        future_map.stash.assert_called_once()
        rows, payload = future_map.stash.call_args.args
        self.assertIs(rows, batch.req_pool_indices)
        self.assertIs(payload.bonus_tokens, batch.seeded[0])
        self.assertEqual(payload.bonus_tokens.tolist(), [5])
        self.assertIsNone(batch.input_ids)


if __name__ == "__main__":
    unittest.main()
