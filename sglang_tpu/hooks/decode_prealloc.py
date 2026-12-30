# SPDX-License-Identifier: Apache-2.0
"""Use the overlap decoder's deferred preallocation path on TPU.

Why: looking up a prefix and reserving transfer pages can delay the next
     decode launch, even when those pages belong to a future request.
How: AROUND process_decode_queue opts into the loop's existing deferred
     allocation. AROUND _preallocate_new_requests scopes a fence hint to
     the matching post-launch allocation, before the loop queues the result.
Upstream PR or issue: sgl-project/sglang-torchtpu#3020 (b4f888ee82).
Remove when: the overlap scheduler exposes this choice to backends and
             registers launched forwards before deferred allocation.
"""

from __future__ import annotations

import logging

from sglang.srt.plugins.hook_registry import HookType
from sglang.srt.runtime_context import get_disagg, get_parallel

from sglang_tpu.envs import envs

logger = logging.getLogger(__name__)
_TARGET = "sglang.srt.disaggregation.decode.SchedulerDisaggregationDecodeMixin"


def defer_until_launch(original, self, defer_prealloc=False):
    # Only this loop consumes the return value. Host receives, HiSparse
    # and PP decode have different admission or transfer ordering.
    if (
        defer_prealloc
        or not self.enable_overlap
        or self.enable_hisparse
        or get_parallel().pp_size != 1
        or get_disagg().disaggregation_decode_host_receive_threshold != 1
        or self.kv_free_fence is None
    ):
        return original(self, defer_prealloc=defer_prealloc)

    due = original(self, defer_prealloc=True)
    if due:
        # The overlap loop calls _preallocate_new_requests exactly once
        # for this poll, even when it found no batch to run.
        self._tpu_prealloc_due = True
    return due


def allocate_after_launch(original, self):
    if not getattr(self, "_tpu_prealloc_due", False):
        return original(self)
    self._tpu_prealloc_due = False
    with self.kv_free_fence.decode_preallocation():
        return original(self)


def hook_specs():
    if not envs.SGLANG_TPU_DECODE_DEFER_PREALLOC.get():
        return []
    logger.info("TPU decode: registering deferred transfer preallocation")
    return [
        (_TARGET + ".process_decode_queue", defer_until_launch, HookType.AROUND),
        (
            _TARGET + "._preallocate_new_requests",
            allocate_after_launch,
            HookType.AROUND,
        ),
    ]
