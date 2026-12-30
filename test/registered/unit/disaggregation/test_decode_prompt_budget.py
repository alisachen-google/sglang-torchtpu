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
        decode_join_bypasses=0,
        decode_join_idle_passes=0,
        kv=SimpleNamespace(restore_done_event=None, kv_committed_len=None),
        init_next_round_input=Mock(),
    )


def admit(
    running,
    waiting,
    *,
    budget,
    floor,
    cap=4,
    ready=None,
    probe_only=False,
    row_cost=0,
    bypasses=0,
    idle_passes=0,
    priority=False,
):
    batch = SimpleNamespace(reqs=running, batch_size=lambda: len(running))
    scheduler = SimpleNamespace(
        grammar_manager=SimpleNamespace(has_waiting_grammars=lambda: False),
        waiting_queue=waiting,
        running_reqs=[],
        enable_priority_scheduling=priority,
        policy=SimpleNamespace(calc_priority=lambda queue, batch: queue),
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
        envs.SGLANG_DECODE_JOIN_ROW_COST_TOKENS.override(row_cost),
        envs.SGLANG_DECODE_JOIN_MAX_BYPASSES.override(bypasses),
        envs.SGLANG_DECODE_JOIN_MAX_IDLE_PASSES.override(idle_passes),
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


@pytest.mark.parametrize(
    "lengths,budget,row_cost,floor,cap,expected",
    [
        ([2, 2], 10, 3, 1, 4, 2),  # exact fit
        ([2, 2], 9, 3, 1, 4, 1),
        ([2, 2, 1], 4, 7, 2, 4, 2),  # fill the floor despite the charge
        ([2, 2, 1], 0, 7, 1, 2, 2),  # disabled budget
        ([2, 2, 1], 4, -7, 1, 4, 2),  # negative cost cannot grant credit
        ([2, 2, 1], 4, 2, 5, 2, 2),  # never cross the row cap
    ],
)
def test_fixed_cost_on_new_rows(lengths, budget, row_cost, floor, cap, expected):
    waiting = list(map(request, lengths))
    joined, _, _ = admit(
        [], waiting, budget=budget, floor=floor, cap=cap, row_cost=row_cost
    )
    assert joined == waiting[:expected]
    assert all(not r.init_next_round_input.called for r in waiting[expected:])


def test_fixed_cost_includes_running_rows_and_preserves_ready_order():
    # A resident user consumes 4. The next would cost 7. Do not let
    # a cheaper ready user pass it in the same iteration.
    big, small = request(4), request(1)
    joined, _, _ = admit([request(1)], [big, small], budget=10, floor=1, row_cost=3)
    assert not joined
    assert not big.init_next_round_input.called
    assert not small.init_next_round_input.called


def test_fixed_cost_excludes_completed_probe_and_pending_restores():
    probe = request(50, "HEALTH_CHECK_done")
    probe.finished = lambda: True
    pending, ready, later = request(7), request(1), request(1)
    for r in (pending, ready, later):
        r.kv.restore_done_event = object()
    joined, restore, _ = admit(
        [probe, request(1)],
        [pending, ready, later],
        budget=8,
        floor=1,
        row_cost=3,
        ready={id(ready), id(later)},
    )
    assert joined == [ready]
    restore.assert_called_once_with(ready, None)


def test_progress_after_bounded_bypasses():
    long = request(100)
    inside = [request(8)]
    params = dict(budget=12, floor=1, bypasses=2)
    # Polling without an admission does not use a credit.
    for _ in range(3):
        assert not admit(inside, [long, request(5)], **params)[0]
        assert long.decode_join_bypasses == 0
    for count in range(1, 3):
        short = request(4)
        assert admit(inside, [long, short], **params)[0] == [short]
        assert long.decode_join_bypasses == count
    assert not admit(inside, [long, request(1)], **params)[0]
    long.init_next_round_input.assert_not_called()
    # A freed floor slot must still admit a prompt larger than the limit.
    assert admit([], [long, request(1)], **params)[0] == [long]


def test_charge_only_later_admissions_and_respect_each_allowance():
    a, b, c, d, e = [request(n) for n in (1, 40, 2, 41, 3)]
    joined = admit(
        [request(1)],
        [a, b, c, d, e, request(4)],
        budget=30,
        floor=1,
        cap=8,
        bypasses=2,
        row_cost=1,
    )[0]
    assert [r.rid for r in joined] == ["user"] * 3
    assert all(x is y for x, y in zip(joined, [a, c, e], strict=True))
    assert b.decode_join_bypasses == 2
    assert d.decode_join_bypasses == 1
    # A later exhausted blocker closes the pass even if the first has credit.
    assert not admit([a], [d, b, e], budget=20, floor=1, bypasses=2)[0]
    assert d.decode_join_bypasses == 1


def test_limit_applies_to_distance_and_respects_row_cost():
    x, y, z = request(8), request(9), request(1)
    opts = dict(budget=11, floor=1, row_cost=2)
    residents = [request(6)]
    assert not admit(residents, [x, y, z], bypasses=1, **opts)[0]
    assert not admit(residents, [x, y, z], bypasses=-1, **opts)[0]
    assert not admit(residents, [x, y, request(2)], bypasses=2, **opts)[0]
    assert admit(residents, [x, y, z], bypasses=2, **opts)[0] == [z]
    assert x.decode_join_bypasses == y.decode_join_bypasses == 1


class Ordered(list):
    def reorder(self, order):
        self[:] = order


def test_no_bypass_with_explicit_priority_or_without_budget():
    x, y = request(12), request(2)
    queued = Ordered([x, y])
    assert not admit(
        [request(3)],
        queued,
        budget=10,
        floor=1,
        bypasses=2,
        priority=True,
    )[0]
    assert admit([request(3)], queued, budget=0, floor=1, cap=2, bypasses=2)[0] == [x]
    assert x.decode_join_bypasses == y.decode_join_bypasses == 0


def test_backfill_only_ready_copies_and_continue_to_retire_probes():
    pending, barrier, fit = request(99), request(20), request(2)
    for req in (pending, barrier, fit):
        req.kv.restore_done_event = object()
    probe = request(1, "HEALTH_CHECK_idle")
    probe.health_check_admission_seq = 0
    joined, restore, retire = admit(
        [request(8)],
        [pending, barrier, fit, request(1), probe],
        budget=10,
        floor=1,
        bypasses=1,
        ready={id(barrier), id(fit)},
    )
    assert joined == [fit]
    restore.assert_called_once_with(fit, None)
    assert pending.decode_join_bypasses == 0
    assert barrier.decode_join_bypasses == 1
    assert retire.call_args.args[1] is probe
    barrier.init_next_round_input.assert_not_called()
    pending.init_next_round_input.assert_not_called()


@pytest.mark.parametrize("bypasses", [0, 3])
def test_empty_join_passes_eventually_let_one_ready_head_pass(bypasses):
    first, second = request(100), request(99)
    busy = [request(7)]
    cfg = {"budget": 10, "floor": 1, "idle_passes": 2, "bypasses": bypasses}
    for count in (1, 2):
        assert not admit(busy, [first, second], **cfg)[0]
        assert first.decode_join_idle_passes == count
        assert second.decode_join_idle_passes == 0
        assert first.decode_join_bypasses == 0
        first.init_next_round_input.assert_not_called()
    assert admit(busy, [first, second], **cfg)[0] == [first]
    assert first.decode_join_idle_passes == second.decode_join_idle_passes == 0
    # The same request returning to the queue has to wait again.
    assert not admit(busy, [first], **cfg)[0]


def test_successful_backfill_does_not_charge_an_empty_pass():
    head, later = request(11), request(3)
    cfg = {"budget": 10, "floor": 1, "idle_passes": 1, "bypasses": 2}
    busy = [request(7)]
    assert admit(busy, [head, later], **cfg)[0] == [later]
    assert head.decode_join_idle_passes == 0
    assert head.decode_join_bypasses == 1
    assert not admit(busy, [head], **cfg)[0]
    # Limit met. The original head takes precedence over a new fit.
    assert admit(busy, [head, request(1)], **cfg)[0] == [head]
    assert head.decode_join_bypasses == 1


def test_empty_pass_requires_capacity_readiness_and_user_admission():
    head, busy = request(30), [request(20)]
    cfg = {"budget": 10, "floor": 1, "idle_passes": 1}
    assert not admit(busy, [head], cap=1, **cfg)[0]
    assert not admit(busy, [head], probe_only=True, **cfg)[0]
    head.kv.restore_done_event = object()
    assert not admit(busy, [head], ready=set(), **cfg)[0]
    assert head.decode_join_idle_passes == 0
    assert not admit(busy, [head], ready={id(head)}, **cfg)[0]
    assert head.decode_join_idle_passes == 1
    joined, restore, _ = admit(busy, [head], ready=set(), **cfg)
    assert not joined
    restore.assert_not_called()
    assert head.decode_join_idle_passes == 1
    joined, restore, _ = admit(busy, [head], ready={id(head)}, **cfg)
    assert joined == [head]
    restore.assert_called_once_with(head, None)


def test_partial_admission_does_not_accelerate_the_next_request():
    first, second = request(3), request(8)
    cfg = {"budget": 10, "floor": 1, "idle_passes": 1, "priority": True}
    assert admit([request(7)], Ordered([first, second]), **cfg)[0] == [first]
    assert second.decode_join_idle_passes == 0
    assert not admit([first], Ordered([second, request(1)]), **cfg)[0]
    assert admit([first], Ordered([second, request(1)]), **cfg)[0] == [second]


@pytest.mark.parametrize("idle_passes", [-1, 0])
def test_default_and_negative_values_keep_budget(idle_passes):
    head = request(30)
    for _ in range(4):
        assert not admit(
            [request(6)], [head], budget=10, floor=1, idle_passes=idle_passes
        )[0]
    assert head.decode_join_idle_passes == 0


def test_disabled_budget_keeps_normal_admissions_with_idle_limit():
    ready = [request(n) for n in (100, 200, 300)]
    assert admit([], ready, cap=2, budget=0, floor=1, idle_passes=1)[0] == ready[:2]


def test_idle_relief_respects_row_cost_floor_and_probe_retirement():
    head = request(2)
    probe = request(1, "HEALTH_CHECK_idle")
    probe.health_check_admission_seq = 0
    cfg = {"budget": 10, "floor": 1, "idle_passes": 1, "row_cost": 1}
    joined, _, retire = admit([request(7)], [head, probe], **cfg)
    assert not joined
    assert retire.call_args.args[1] is probe
    assert head.decode_join_idle_passes == 1
    assert admit([], [head], **cfg)[0] == [head]
    assert head.decode_join_idle_passes == 0
