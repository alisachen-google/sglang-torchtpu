"""Exercise the real ready-queue walk before disaggregated decode."""

from random import Random
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from sglang.srt.disaggregation import decode
from sglang.srt.environ import envs
from sglang.srt.managers import schedule_policy
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def request(tokens, rid="user"):
    return SimpleNamespace(
        rid=rid,
        origin_input_ids=range(tokens),
        decode_join_bypasses=0,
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
    priority=False,
    target=0,
    policy_key=None,
):
    batch = SimpleNamespace(reqs=running, batch_size=lambda: len(running))
    scheduler = SimpleNamespace(
        grammar_manager=SimpleNamespace(has_waiting_grammars=lambda: False),
        waiting_queue=waiting,
        running_reqs=[],
        enable_priority_scheduling=priority,
        policy=SimpleNamespace(
            calc_priority=lambda queue, batch: (
                sorted(queue, key=policy_key) if policy_key else queue
            )
        ),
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
        envs.SGLANG_DECODE_JOIN_TARGET_TOKENS_PER_REQUEST.override(target),
        patch.object(decode, "get_disagg", return_value=config),
        patch.object(decode, "decode_admission_key", return_value=policy_key),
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


def test_no_bypass_with_explicit_priority_or_without_budget():
    class Ordered(list):
        def reorder(self, order):
            self[:] = order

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
    assert admit(
        [request(3)],
        queued,
        priority=True,
        budget=0,
        floor=1,
        target=3,
        bypasses=2,
        cap=2,
    )[0] == [x]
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


@pytest.mark.parametrize(
    "active,expected",
    [
        (18, 2),  # a long active prompt favors a short join
        (2, 1),  # short favors long
        (10, 0),  # exact match
        (30, 2),  # every choice goes over the target
        (6, 0),  # equal distance preserves order
    ],
)
def test_join_target_uses_resident_length(active, expected):
    q = list(map(request, [10, 18, 2]))
    original = q.copy()
    joined, _, _ = admit(
        [request(active)], q, budget=0, floor=1, target=10, bypasses=2, cap=2
    )
    assert q == original and joined == [q[expected]]
    assert [r.decode_join_bypasses for r in q] == [int(i < expected) for i in range(3)]
    for req in q:
        assert req.init_next_round_input.call_count == int(req is q[expected])


def test_join_target_counts_each_overtake_and_protects_the_head():
    q = list(map(request, [100, 10, 10, 10]))
    active = [request(10)]
    joined, _, _ = admit(active, q, budget=0, floor=1, target=10, bypasses=2, cap=3)
    assert joined == q[1:3]
    assert q[0].decode_join_bypasses == 2
    next_batch, _, _ = admit(
        active, [q[0], q[3]], budget=0, floor=1, target=10, bypasses=2, cap=2
    )
    assert next_batch == [q[0]]
    assert not q[3].init_next_round_input.called


def test_join_target_respects_an_interior_barrier_and_scan_limit():
    q = list(map(request, [20, 18, 10]))
    q[1].decode_join_bypasses = 2
    assert admit([request(10)], q, budget=0, floor=1, target=10, bypasses=2, cap=2)[
        0
    ] == [q[1]]
    q = list(map(request, [20, 18, 10]))
    assert admit([request(10)], q, budget=0, floor=1, target=10, bypasses=1, cap=2)[
        0
    ] == [q[1]]


def test_join_target_starts_idle_with_head_then_recomputes():
    q = list(map(request, [17, 12, 3, 10, 1]))
    joined, _, _ = admit([], q, budget=0, floor=1, target=10, bypasses=4, cap=3)
    assert joined == [q[0], q[2], q[3]]
    assert q[1].decode_join_bypasses == 2


def test_join_target_bypasses_disabled_and_prompt_budget_precedence():
    q = list(map(request, [30, 1]))
    active = [request(19)]
    assert admit(active, q, budget=0, floor=1, target=10, cap=2)[0] == q[:1]
    assert admit(active, q, budget=0, floor=1, bypasses=1, cap=2)[0] == q[:1]
    assert (
        admit(active, q, budget=100, floor=1, target=10, bypasses=1, cap=2)[0] == q[:1]
    )
    assert admit(active, q, budget=19, floor=1, target=10, bypasses=1, cap=2)[0] == []
    assert admit(active, q, budget=0, floor=1, target=10, bypasses=1, cap=3)[0] == q
    assert admit(active, q, budget=0, floor=1, target=10, bypasses=1, cap=1)[0] == []
    assert not any(r.decode_join_bypasses for r in q)


def test_join_target_keeps_health_and_restore_paths():
    q = list(map(request, [20, 1]))
    active = [request(19)]
    probe = request(1, "HEALTH_CHECK_idle")
    probe.health_check_admission_seq = 0
    joined, _, retire = admit(
        active, [*q, probe], budget=0, floor=1, target=10, bypasses=2, cap=2
    )
    assert joined == q[:1]
    assert retire.call_args.args[1] is probe
    q[1].kv.restore_done_event = object()
    joined, restore, _ = admit(
        active, q, budget=0, floor=1, target=10, bypasses=2, cap=2, ready={id(q[1])}
    )
    assert joined == q[:1]
    restore.assert_not_called()
    assert not any(r.decode_join_bypasses for r in q)


def test_join_target_after_lpf_respects_bypasses_across_calls():
    class Ordered(list):
        def reorder(self, order):
            self[:] = order

    early, long, short = request(8), request(20), request(1)
    for i, req in enumerate((early, long, short)):
        req.arrival_seq = i
    queue = Ordered([early, long, short])
    opts = dict(
        budget=0,
        floor=1,
        cap=2,
        target=10,
        bypasses=1,
        policy_key=schedule_policy.longest_prompt_key,
    )
    with patch.object(
        schedule_policy,
        "get_schedule",
        return_value=SimpleNamespace(lpf_yield_tokens_per_arrival=1),
    ):
        joined, _, _ = admit([request(12)], queue, **opts)
        assert queue == [long, early, short] and joined == [early]
        assert long.decode_join_bypasses == 1
        queue.remove(early)
        assert admit([request(19)], queue, **opts)[0] == [long]
        assert long.decode_join_bypasses == 1


def test_join_target_fills_available_slots_and_charges_only_actual_passes():
    rng = Random(617)
    for _ in range(100):
        n = rng.randrange(2, 24)
        slots = rng.randrange(1, n)
        limit = rng.randint(1, 6)
        running = [request(rng.randint(1, 40)) for _ in range(rng.randrange(5))]
        queue = [request(rng.randint(1, 40), str(i)) for i in range(n)]
        before = [rng.randint(0, limit) for _ in queue]
        for req, count in zip(queue, before):
            req.decode_join_bypasses = count
        joined = decode._balanced_decode_joins(queue, running, slots, 20, limit)
        assert len(joined) == slots
        remaining = queue.copy()
        if not running:
            assert joined[0] is queue[0]
        for req in joined:
            k = remaining.index(req)
            assert k <= limit
            for skipped in remaining[:k]:
                before[int(skipped.rid)] += 1
            remaining.pop(k)
        assert max(before) <= limit
        assert [r.decode_join_bypasses for r in queue] == before


def test_automatic_target_tracks_occupied_rows_without_reading_generated_tokens():
    context = decode._DecodeJoinContext()
    assert context.observe([]) == 0
    assert context.observe([request(4), request(8)]) == 6
    assert context.observe([request(21)]) == 11
    assert context.observe([]) == 0
    assert (context.tokens, context.rows) == (33, 3)


def test_automatic_target_requires_competing_lpf_users_and_never_samples_a_probe():
    s = SimpleNamespace()
    active = [request(12)]
    waiting = [request(2), request(14)]
    with (
        envs.SGLANG_DECODE_JOIN_TARGET_TOKENS_PER_REQUEST.override(-1),
        patch.object(decode, "decode_admission_key", return_value=None) as key,
    ):
        assert decode._decode_join_target(s, active, waiting) == 0
        key.return_value = schedule_policy.longest_prompt_key
        assert decode._decode_join_target(s, [], waiting) == 0
        probe = request(1, "HEALTH_CHECK_testing")
        assert decode._decode_join_target(s, active, [probe, *waiting]) == 0
        assert not hasattr(s, "_decode_join_context")
        assert decode._decode_join_target(s, active, waiting) == 12
        assert decode._decode_join_target(s, [request(4)], waiting) == 8
        other = SimpleNamespace()
        assert decode._decode_join_target(other, [request(4)], waiting) == 4
        assert s._decode_join_context.rows == 2


def test_automatic_target_fills_slots_and_bounds_overtakes():
    class Ordered(list):
        def reorder(self, order):
            self[:] = order

    a, b, c = request(20), request(8), request(6)
    opts = dict(
        budget=0,
        floor=1,
        cap=2,
        target=-1,
        bypasses=1,
        policy_key=schedule_policy.longest_prompt_key,
    )
    with patch.object(
        schedule_policy,
        "get_schedule",
        return_value=SimpleNamespace(lpf_yield_tokens_per_arrival=1),
    ):
        for i, req in enumerate((a, b, c)):
            req.arrival_seq = i
        q = Ordered([c, b, a])
        assert admit([request(8)], q, **opts)[0] == [b]
        assert a.decode_join_bypasses == 1
        q.remove(b)
        assert admit([request(6)], q, **opts)[0] == [a]
        assert a.decode_join_bypasses == 1


@pytest.mark.parametrize(
    "options",
    [
        dict(target=0),
        dict(bypasses=0),
        dict(priority=True),
        dict(budget=50),
    ],
)
def test_auto_respects_disabled_priority_and_budget_paths(options):
    class Ordered(list):
        def reorder(self, order):
            self[:] = order

    a, b = request(20), request(8)
    a.arrival_seq, b.arrival_seq = 0, 1
    opts = dict(
        budget=0,
        floor=1,
        cap=2,
        target=-1,
        bypasses=1,
        policy_key=schedule_policy.longest_prompt_key,
    )
    opts.update(options)
    with patch.object(
        schedule_policy,
        "get_schedule",
        return_value=SimpleNamespace(lpf_yield_tokens_per_arrival=1),
    ):
        assert admit([request(8)], Ordered([a, b]), **opts)[0] == [a]
        assert a.decode_join_bypasses == 0


def test_balance_only_the_floor_then_backfill_in_ready_order():
    blocked, near, first, later = [request(n) for n in (40, 2, 7, 4)]
    waiting = [blocked, near, first, later]
    joined, _, _ = admit(
        [request(18)],
        waiting,
        cap=3,
        budget=33,
        floor=2,
        target=10,
        row_cost=2,
        bypasses=2,
    )
    # 18 + 2 brings the mean to 10. The first remaining fit costs
    # 7 + 2 and uses all remaining credit, including the per-row cost.
    assert joined == [near, first]
    assert waiting == [blocked, near, first, later]
    assert [r.decode_join_bypasses for r in waiting] == [2, 0, 0, 0]


def test_floor_and_optional_rows_share_a_single_overtake_limit():
    blocked, near, first, later = [request(n) for n in (60, 2, 7, 4)]
    waiting = [blocked, near, first, later]
    joined, _, _ = admit(
        [request(18)],
        waiting,
        cap=4,
        budget=40,
        floor=2,
        target=10,
        bypasses=2,
    )
    # The remaining 13 tokens could fit the last request too, but
    # the head already yielded once at the floor and once above it.
    assert joined == [near, first]
    assert blocked.decode_join_bypasses == 2
    again, _, _ = admit(
        [request(18)],
        [blocked, later],
        cap=2,
        budget=40,
        floor=2,
        target=10,
        bypasses=2,
    )
    assert again == [blocked]
    assert blocked.decode_join_bypasses == 2


@pytest.mark.parametrize("target", [-1, 0])
def test_budgeted_floor_needs_an_explicit_positive_target(target):
    waiting = [request(n) for n in (40, 2, 7)]
    joined, _, _ = admit(
        [request(18)],
        waiting,
        cap=3,
        budget=22,
        floor=2,
        target=target,
        bypasses=2,
    )
    assert joined == waiting[:1]
    assert not any(r.decode_join_bypasses for r in waiting)


def test_floor_never_reorders_health_or_restoring_rows():
    a, b, c = [request(n) for n in (40, 2, 7)]
    opts = dict(cap=3, budget=22, floor=2, target=10, bypasses=2)
    probe = request(1, "HEALTH_CHECK_idle")
    probe.health_check_admission_seq = 0
    joined, _, retire = admit([request(18)], [a, b, c, probe], **opts)
    assert joined == [a]
    assert retire.call_args.args[1] is probe
    for req in (a, b, c):
        req.kv.restore_done_event = object()
    joined, restore, _ = admit(
        [request(18)], [a, b, c], ready={id(a), id(b), id(c)}, **opts
    )
    assert joined == [a]
    assert restore.call_args.args[0] is a
    assert not any(r.decode_join_bypasses for r in (a, b, c))


def test_balance_recomputes_the_floor_as_rows_join():
    a, b, c, d, e = [request(n) for n in (24, 4, 6, 11, 2)]
    waiting = [a, b, c, d, e]
    joined, _, _ = admit(
        [request(15)], waiting, cap=4, budget=33, floor=3, target=10, bypasses=4
    )
    # The first two distances tie at 4 and 6. Ready order picks 4
    # and the next desired length becomes 11. Only 2 fits above the floor.
    assert joined == [b, d, e]
    assert [r.decode_join_bypasses for r in waiting] == [3, 0, 2, 0, 0]
