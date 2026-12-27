"""Exercise the real ready-queue walk before disaggregated decode."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from sglang.srt.disaggregation import decode
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def request(tokens, rid="user"):
    return SimpleNamespace(
        rid=rid,
        origin_input_ids=range(tokens),
        kv=SimpleNamespace(restore_done_event=None, kv_committed_len=None),
        init_next_round_input=Mock(),
    )


def admit(running, waiting, *, budget, floor, cap=4, ready=None, probe_only=False):
    batch = SimpleNamespace(reqs=running, batch_size=lambda: len(running))
    scheduler = SimpleNamespace(
        grammar_manager=SimpleNamespace(has_waiting_grammars=lambda: False),
        waiting_queue=waiting,
        running_reqs=[],
        enable_priority_scheduling=False,
        req_to_token_pool=SimpleNamespace(size=cap),
        max_running_requests=cap,
        token_to_kv_pool_allocator=None,
        tree_cache=None,
        model_config=None,
        enable_overlap=True,
        spec_algorithm=None,
        health_monitor=SimpleNamespace(completion_seq=1),
        _start_host_restores=Mock(),
        _host_restores_ready=lambda: ready,
    )
    config = SimpleNamespace(
        disaggregation_decode_host_receive_threshold=int(ready is None),
        disaggregation_decode_enable_radix_cache=False,
    )
    with (
        envs.SGLANG_DECODE_JOIN_PROMPT_TOKENS.override(budget),
        envs.SGLANG_DECODE_JOIN_MIN_RUNNING.override(floor),
        patch.object(decode, "get_disagg", return_value=config),
        patch.object(decode, "decode_admission_key", return_value=None),
        patch.object(decode, "move"),
        patch.object(decode, "set_time_batch"),
        patch.object(decode, "finish_restore_kv_cache") as restore,
        patch.object(decode, "retire_decode_probe") as retire,
        patch.object(decode.ScheduleBatch, "init_new") as init,
    ):
        result = decode.SchedulerDisaggregationDecodeMixin._get_new_prebuilt_batch(
            scheduler, batch, health_check_only=probe_only
        )
    joined = [] if result is None else init.call_args.args[0]
    return joined, restore, retire


@pytest.mark.parametrize(
    "running,waiting,budget,floor,cap,expected",
    [
        ([7], [4, 1], 0, 1, 4, 2),  # row limit only
        ([7], [3, 1], 10, 1, 4, 1),  # equality
        ([7], [4, 1], 10, 1, 4, 0),  # do not bypass a large ready user
        ([5], [2, 3, 1], 10, 1, 4, 2),  # count this pass's joins
        ([], [15, 1], 10, 0, 4, 1),  # idle progress
        ([20], [5, 1], 10, 2, 4, 1),  # refill to floor
        ([20], [5, 1], 10, 4, 2, 1),  # row cap wins
        ([20], [5, 1], 10, 4, 1, 0),
    ],
)
def test_ready_prefix(running, waiting, budget, floor, cap, expected):
    users = list(map(request, waiting))
    joined, _, _ = admit(
        list(map(request, running)), users, budget=budget, floor=floor, cap=cap
    )
    assert joined == users[:expected]
    assert all(not u.init_next_round_input.called for u in users[expected:])


def test_restore_readiness_precedes_budget_and_deferred_copy_stays_owned():
    pending, ready, blocked = request(99), request(2), request(5)
    pending.kv.restore_done_event = object()
    ready.kv.restore_done_event = object()
    blocked.kv.restore_done_event = object()
    joined, restore, _ = admit(
        [request(8)],
        [pending, ready, blocked],
        budget=10,
        floor=1,
        ready={id(ready), id(blocked)},
    )
    assert joined == [ready]
    restore.assert_called_once_with(ready, None)
    blocked.init_next_round_input.assert_not_called()


def test_retire_probe_after_blocked_user():
    probe = request(1, "HEALTH_CHECK_idle")
    probe.health_check_admission_seq = 0
    joined, _, retire = admit([request(10)], [request(1), probe], budget=10, floor=1)
    assert not joined
    assert retire.call_args.args[1] is probe


def test_completed_probe_does_not_consume_user_budget():
    probe = request(50, "HEALTH_CHECK_done")
    probe.finished = lambda: True
    user = request(1)
    joined, _, _ = admit([probe, request(9)], [user], budget=10, floor=1)
    assert joined == [user]


def test_idle_probe_can_run_alone():
    probe = request(20, "HEALTH_CHECK_idle")
    probe.health_check_admission_seq = 1
    joined, _, _ = admit([], [probe], budget=10, floor=1, probe_only=True)
    assert joined == [probe]
