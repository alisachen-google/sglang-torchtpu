# SPDX-License-Identifier: Apache-2.0
"""Batch native Raiden completion scans on PP decode.

Why: Each receiver poll scans every room on its manager.
How: Put the poll list and the direct pending-metadata loop in independent
     thread-local scopes. Only Raiden pipeline receivers use the scopes.
Upstream PR or issue: sgl-project/sglang-torchtpu#3112.
Remove when: the transport API supplies a batch poll or #3112 lands.
"""

from sglang.srt.plugins.hook_registry import HookType
from sglang_tpu.disaggregation.receiver_poll import poll_receivers


def hook_specs():
    return [
        (target, poll_receivers, HookType.AROUND)
        for target in (
            "sglang.srt.disaggregation.utils._poll_with_failure_injection",
            "sglang.srt.disaggregation.decode.DecodeTransferQueue.publish_pending_metadata",
        )
    ]
