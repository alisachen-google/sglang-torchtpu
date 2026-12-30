# SPDX-License-Identifier: Apache-2.0
"""Exercise the overlap queue and the TPU fence with a CPU scheduler."""

from types import MethodType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from sglang.srt.disaggregation.decode import (
    SchedulerDisaggregationDecodeMixin as Decode,
)
from sglang.srt.plugins.hook_registry import HookType, _wrap_fn
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci

from sglang_tpu.envs import envs
from sglang_tpu.hooks import decode_prealloc as hooks
from sglang_tpu.kv_free_fence import KVFreeFence

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def test_deferred_hooks_are_opt_in():
    with envs.SGLANG_TPU_DECODE_DEFER_PREALLOC.override(False):
        assert hooks.hook_specs() == []
    with envs.SGLANG_TPU_DECODE_DEFER_PREALLOC.override(True):
        assert len(hooks.hook_specs()) == 2


@pytest.mark.parametrize(
    "pp,overlap,sparse,receive,fence,already",
    [
        (2, True, False, 1, True, False),
        (1, False, False, 1, True, False),
        (1, True, True, 1, True, False),
        (1, True, False, 0.5, True, False),
        (1, True, False, 1, False, False),
        (1, True, False, 1, True, True),
    ],
)
def test_other_decoders_keep_their_own_policy(
    pp, overlap, sparse, receive, fence, already
):
    scheduler = SimpleNamespace(
        enable_overlap=overlap,
        enable_hisparse=sparse,
        kv_free_fence=Mock() if fence else None,
    )
    original = Mock(return_value=True)
    with (
        patch.object(hooks, "get_parallel", return_value=SimpleNamespace(pp_size=pp)),
        get_context().override_server_args(
            disaggregation_decode_host_receive_threshold=receive
        ),
    ):
        assert hooks.defer_until_launch(original, scheduler, defer_prealloc=already)
    original.assert_called_once_with(scheduler, defer_prealloc=already)
    assert not hasattr(scheduler, "_tpu_prealloc_due")


def step(*, busy=True, enabled=True, sync=False, retracted=False, interval=1):
    log = []
    s = SimpleNamespace(
        gracefully_exit=False,
        pause_state=SimpleNamespace(paused=False),
        increment_scheduler_iterations=Mock(),
        ingest_requests=Mock(),
        scheduler_stage_metrics=None,
        enable_overlap=True,
        enable_hisparse=False,
        enable_decode_hicache=False,
        waiting_queue=[],
        tree_cache=SimpleNamespace(linker=None),
        should_process_last_batch_early=lambda last: False,
        running_batch=None,
        chunked_req=None,
        ngram_embedding_manager=SimpleNamespace(prepare_for_forward=lambda b, **kw: b),
        _flush_staging_scatters=Mock(),
        _apply_war_barrier=lambda: log.append("barrier"),
        launch_batch_sample_if_needed=Mock(),
        on_idle=lambda: log.append("idle"),
        kv_free_fence=KVFreeFence(lambda: log.append("synchronize")),
    )

    def allocate(queue):
        assert queue is s.disagg_decode_transfer_queue.queue
        log.append("allocate")
        if sync:
            s.kv_free_fence.wait_for_in_flight()

    def transferred(queue):
        assert queue is s.waiting_queue
        log.append("poll")
        return []

    def launch(batch):
        log.append("launch")
        s.kv_free_fence.after_in_flight(lambda: log.append("release"))
        return SimpleNamespace(copy_done=None)

    def stop(*args):
        s.gracefully_exit = True

    s.disagg_decode_prealloc_queue = SimpleNamespace(
        retracted_queue=[object()] if retracted else [],
        prefetch_prefill_dp_rank_queries=Mock(),
        publish_pending_destinations=Mock(),
        move_resumed=Mock(),
        move_preallocated=allocate,
    )
    s.disagg_decode_transfer_queue = SimpleNamespace(
        queue=[],
        move_transferred=transferred,
        publish_pending_metadata=Mock(),
        resolve_deferred_releases=Mock(),
    )
    s.invariant_checker = SimpleNamespace(run=stop)
    s.get_next_disagg_decode_batch_to_run = lambda **kw: SimpleNamespace(
        running_batch=None, batch_to_run=Mock() if busy else None
    )
    s.run_batch = launch
    s.process_decode_queue = MethodType(Decode.process_decode_queue, s)
    s._preallocate_new_requests = MethodType(Decode._preallocate_new_requests, s)
    with envs.SGLANG_TPU_DECODE_DEFER_PREALLOC.override(enabled):
        specs = hooks.hook_specs()
    for target, hook, kind in specs:
        owner, name = target.rsplit(".", 1)
        assert owner == f"{Decode.__module__}.{Decode.__name__}"
        assert kind == HookType.AROUND
        setattr(s, name, MethodType(_wrap_fn(getattr(Decode, name), hook, kind), s))
    with (
        patch.object(hooks, "get_parallel", return_value=SimpleNamespace(pp_size=1)),
        get_context().override_server_args(
            disaggregation_decode_host_receive_threshold=1,
            disaggregation_decode_polling_interval=interval,
            disaggregation_decode_enable_offload_kvcache=False,
        ),
    ):
        Decode.event_loop_overlap_disagg_decode(s)
    assert not getattr(s, "_tpu_prealloc_due", False)
    return s, log


@pytest.mark.parametrize(
    "kwargs,expected",
    [
        ({"enabled": False}, ["allocate", "poll", "launch", "barrier"]),
        ({}, ["poll", "launch", "allocate", "barrier"]),
        (
            {"sync": True},
            ["poll", "launch", "allocate", "synchronize", "release", "barrier"],
        ),
        ({"busy": False}, ["poll", "allocate", "idle"]),
        ({"retracted": True}, ["poll", "launch", "barrier"]),
        ({"interval": 2}, ["launch", "barrier"]),
    ],
)
def test_real_loop_order_and_page_reuse(kwargs, expected):
    s, log = step(**kwargs)
    assert log == expected
    if s.result_queue:
        _, result = s.result_queue.popleft()
        s.kv_free_fence.on_forward_done(result)
        assert log.count("release") == 1


def test_failed_or_nested_allocation_does_not_mark_another_forward_launched():
    log = []
    fence = KVFreeFence(lambda: log.append("sync"))
    fence.on_batch_formed()
    with pytest.raises(RuntimeError):
        with fence.decode_preallocation():
            with fence.decode_preallocation():
                fence.wait_for_in_flight()
            raise RuntimeError("abort")
    fence.on_forward_launched(SimpleNamespace(copy_done=None))
    fence.on_batch_formed()
    fence.after_in_flight(lambda: log.append("release"))
    fence.wait_for_in_flight()
    assert log == ["sync", "sync"]
    with fence.decode_preallocation():
        fence.wait_for_in_flight()
    assert log == ["sync", "sync", "sync", "release"]
