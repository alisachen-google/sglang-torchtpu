"""PPFORM lines of a pipeline prefill's first stage (SGLANG_PP_PREFILL_FORM_DIAG):
their format, the reason of a pass that launched nothing, and silence with the
env off."""

import re
import threading
import time
import unittest
from types import SimpleNamespace
from typing import Optional
from unittest.mock import patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation import pp_consensus_store
from sglang.srt.disaggregation.pp_consensus_store import PPConsensusStore
from sglang.srt.environ import envs
from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.schedule_policy import AddReqResult, PrefillAdder
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components import pp_form_diag
from sglang.srt.managers.scheduler_components.pp_form_diag import PPFormDiag
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
    move,
)
from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin
from sglang.srt.runtime_context import get_context, get_parallel

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

# Every line the diag writes: one line, `PPFORM <kind>` then key=value fields.
LINE = re.compile(r"^PPFORM (init|launch|stall|release|error)( [a-z_]+=[^ =]+)+$")
MAX_LINE_CHARS = 400


def fields_of(line: str) -> dict:
    return dict(field.split("=", 1) for field in line.split()[2:])


class _Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now

    def advance(self, ms: float) -> None:
        self.now += ms / 1e3


class _Req:
    owner_list = None

    def __init__(self, rid: str, isl: int = 0, chip: int = 0, host: int = 0):
        self.rid = rid
        self.origin_input_ids = [0] * isl
        self.output_ids = []
        self.prefix_len = chip
        self.host_hit_length = host
        self.host_loaded_length = 0
        self.finished_reason = None
        self.pp_transfer_vote_id: Optional[int] = None
        self.time_stats = SimpleNamespace(
            prefill_transfer_queue_entry_time=0.0, completion_time=0.0
        )

    def needs_host_load_back(self) -> bool:
        return self.host_hit_length > 0


class _TreeCache:
    def __init__(self, clock: _Clock, fence) -> None:
        self.clock = clock
        self.fence = fence

    def match_prefix(self, params):
        self.clock.advance(2)
        return params

    def evict_for_alloc(self, demand):
        self.clock.advance(30)
        self.fence.wait_for_in_flight()

    def init_load_back(self, params):
        self.clock.advance(5)
        self.evict_for_alloc(None)
        return 0, None


class _Fence:
    def __init__(self, clock: _Clock) -> None:
        self.clock = clock

    def wait_for_in_flight(self) -> None:
        self.clock.advance(7)


class _Votes:
    """The first stage's vote store: its own votes, and the time the last
    other stage's vote arrived."""

    def __init__(self) -> None:
        self.own = {}
        self.peer_put = {}
        self.tracked = False

    def __contains__(self, key) -> bool:
        return key in self.own

    def track_peer_put_times(self) -> None:
        self.tracked = True

    def pop_last_peer_put_time(self, key):
        return self.peer_put.pop(key, None)


def _scheduler(clock: _Clock, waiting=(), *, rows_used=24, transferring=6):
    fence = _Fence(clock)
    waiting_queue = IndexedReqList(ListKind.WAITING)
    move(list(waiting), waiting_queue)
    return SimpleNamespace(
        tree_cache=_TreeCache(clock, fence),
        pp_kv_free_fence=fence,
        pp_loop_size=8,
        pp_prefill_running_cap=32,
        pp_group=SimpleNamespace(is_first_rank=True),
        waiting_queue=waiting_queue,
        chunked_req=None,
        mbs=[None] * 8,
        last_mbs=[None] * 8,
        running_batch=None,
        req_to_token_pool=SimpleNamespace(
            size=32,
            pre_alloc_size=16,
            available_size=lambda: 48 - rows_used - transferring,
        ),
        beam_coordinator=SimpleNamespace(
            pending_member_rows=lambda batch: 0, pending_member_rows_of=lambda reqs: 0
        ),
        disagg_prefill_transfer_queue=[object()] * transferring,
        _deferred_chunked_sender_aborts=[],
        disagg_prefill_bootstrap_queue=SimpleNamespace(queue=[object(), object()]),
        pool_stats_observer=SimpleNamespace(
            get_pool_stats=lambda: SimpleNamespace(
                full_available_size=120000,
                full_evictable_size=701760,
                full_num_used=1985280,
                full_capacity=2807040,
            )
        ),
        scheduler_extension=SimpleNamespace(step_limit=8192),
        _pp_transfer_votes=_Votes(),
    )


class TestPPFormReasons(CustomTestCase):
    def test_row_limit_names_the_term_at_its_limit(self):
        rows = dict(admitted=0, mb_room=4, free_rows=3, cap_room=2)
        cases = [
            (dict(mb_room=0), pp_form_diag.MB_ROWS_FULL),
            (dict(free_rows=0), pp_form_diag.NO_FREE_ROW),
            (dict(cap_room=0), pp_form_diag.RUNNING_CAP),
            (dict(cap_room=-3), pp_form_diag.RUNNING_CAP),
            # The cap does not apply (not a pipeline prefill), rows remain.
            (dict(cap_room=None), pp_form_diag.ROW_LIMIT),
            # One request is admitted already and the cap has one row.
            (dict(admitted=1, cap_room=1), pp_form_diag.RUNNING_CAP),
            # The micro-batch's size is read first.
            (dict(mb_room=0, free_rows=0, cap_room=0), pp_form_diag.MB_ROWS_FULL),
        ]
        for change, reason in cases:
            with self.subTest(change=change):
                self.assertEqual(
                    pp_form_diag.row_limit_reason(**{**rows, **change}), reason
                )

    def test_parked_chunk_tells_memory_from_the_step_budget(self):
        self.assertEqual(
            pp_form_diag.chunk_parked_reason(SimpleNamespace(chunked_req_waits=True)),
            pp_form_diag.CHUNK_NO_MEMORY,
        )
        self.assertEqual(
            pp_form_diag.chunk_parked_reason(SimpleNamespace(chunked_req_waits=False)),
            pp_form_diag.CHUNK_STEP_BUDGET,
        )

    def test_add_result_reasons(self):
        cases = [
            ("NO_TOKEN", dict(refusal="prefill_budget"), "mem_prefill_budget"),
            ("NO_TOKEN", dict(refusal="prefill_alloc"), "mem_prefill_alloc"),
            ("NO_TOKEN", dict(refusal="load_back_budget"), "mem_load_back_budget"),
            ("NO_TOKEN", dict(refusal="state_slots"), "mem_state_slots"),
            ("NO_TOKEN", dict(refusal=None), "no_token"),
            # An adder that does not say (a platform's own early return).
            ("NO_TOKEN", dict(), "no_token"),
            ("UNSCHEDULABLE", dict(refusal="prefill_budget"), "unschedulable"),
            ("OTHER", dict(refusal="load_retry"), "host_load_retry"),
            ("OTHER", dict(refusal=None, step_limit=8192), "adder_other"),
            ("OTHER", dict(), "adder_other"),
        ]
        for name, attrs, reason in cases:
            with self.subTest(name=name, reason=reason):
                self.assertIn(name, AddReqResult.__members__)
                self.assertEqual(
                    pp_form_diag.add_result_reason(name, SimpleNamespace(**attrs)),
                    reason,
                )
                self.assertIn(reason, pp_form_diag.REASONS)

    def test_reasons_are_distinct_words(self):
        self.assertEqual(len(set(pp_form_diag.REASONS)), len(pp_form_diag.REASONS))
        for reason in pp_form_diag.REASONS:
            self.assertRegex(reason, r"^[a-z_]+$")


class TestPPFormLines(CustomTestCase):
    def setUp(self):
        self.clock = _Clock()
        self.lines = []

    def _diag(self, sched) -> PPFormDiag:
        diag = PPFormDiag(sched, emit=self.lines.append, clock=self.clock)
        diag.attach()
        return diag

    def _check_lines(self):
        for line in self.lines:
            self.assertRegex(line, LINE)
            self.assertLess(len(line), MAX_LINE_CHARS)
            self.assertNotIn("\n", line)

    def test_format_line(self):
        self.assertEqual(
            pp_form_diag.format_line(
                "stall", [("reason", "paused"), ("ms", 1.26), ("m", True), ("q", None)]
            ),
            "PPFORM stall reason=paused ms=1.3 m=1 q=-1",
        )

    def test_init_line_names_what_is_timed(self):
        sched = _scheduler(self.clock)
        self._diag(sched)
        (line,) = self.lines
        fields = fields_of(line)
        self.assertEqual(
            fields["timed"],
            "match_prefix,evict_for_alloc,init_load_back,wait_for_in_flight",
        )
        self.assertIn("reclaim_jointly", fields["untimed"])
        self.assertEqual(fields["votes_stamped"], "1")
        self.assertTrue(sched._pp_transfer_votes.tracked)
        self._check_lines()

    def test_launch_line_splits_the_time_since_the_previous_launch(self):
        head = _Req("r-head", isl=262144, chip=211000, host=42952)
        sched = _scheduler(self.clock, [head])
        diag = self._diag(sched)
        batch = ScheduleBatch(reqs=[_Req("r-run", isl=9000, chip=800)])
        batch.extend_num_tokens = 8192
        batch.reqs[0].host_loaded_length = 300
        diag.launched(0, batch)
        self.assertEqual(fields_of(self.lines[-1])["host"], "300")
        self.lines.clear()

        diag.mark(pp_form_diag.SEG_SLOT)
        self.clock.advance(200)
        diag.mark(pp_form_diag.SEG_FORM)
        self.clock.advance(4)
        sched.tree_cache.match_prefix(None)  # 2 ms
        sched.tree_cache.init_load_back(None)  # 5 load, 30 evict, 7 fence
        self.clock.advance(1)
        sched.mbs[1] = batch
        diag.formed(1, batch)
        diag.mark(pp_form_diag.SEG_LAUNCH)
        self.clock.advance(8)
        diag.launched(1, batch)

        (line,) = self.lines
        fields = fields_of(line)
        expected = dict(
            slot=200.0, form=5.0, match=2.0, hostload=5.0, evict=30.0, fence=7.0
        )
        expected["launch"] = 8.0
        for seg in pp_form_diag.SEGMENTS:
            self.assertAlmostEqual(float(fields[seg]), expected.get(seg, 0.0), 1, seg)
        self.assertAlmostEqual(float(fields["dt_ms"]), 257.0, 1)
        self.assertAlmostEqual(
            sum(float(fields[seg]) for seg in pp_form_diag.SEGMENTS), 257.0, 1
        )
        self.assertEqual(
            {key: fields[key] for key in ("mb", "empty", "why", "bs", "new")},
            dict(mb="1", empty="0", why="none", bs="1", new="8192"),
        )
        # The host load was counted by the request's first launch.
        self.assertEqual((fields["prefix"], fields["host"]), ("800", "0"))
        self.assertEqual((fields["infl"], fields["lim"]), ("1", "8192"))
        self._check_lines()

    def test_timed_call_off_the_loop_thread_is_left_alone(self):
        sched = _scheduler(self.clock)
        diag = self._diag(sched)
        thread = threading.Thread(target=sched.tree_cache.evict_for_alloc, args=(None,))
        thread.start()
        thread.join()
        self.assertEqual(diag._acc[pp_form_diag.SEG_EVICT], 0.0)
        self.assertEqual(diag._stack, [])

    def test_empty_passes_fold_into_one_stall_line_per_reason(self):
        head = _Req("r-head", isl=262144, chip=211000, host=42952)
        sched = _scheduler(self.clock, [head])
        diag = self._diag(sched)
        self.lines.clear()
        adder = SimpleNamespace(
            refusal="load_back_budget", step_limit=4096, rem_chunk_tokens=8192
        )
        sched.mbs[3] = object()  # one micro-batch in flight

        self.clock.advance(120)
        for _ in range(3):
            diag.stop_add_result(AddReqResult.NO_TOKEN, head, adder)
            diag.formed(5, None)
            self.clock.advance(100)
        self.assertEqual(self.lines, [])
        # The reason changes: the first run is written, the second starts.
        with get_context().override_server_args(pp_max_micro_batch_size=0):
            diag.stop_rows(0, None)
        diag.formed(6, None)
        self.clock.advance(50)
        batch = ScheduleBatch(reqs=[head])
        diag.formed(7, batch)
        diag.launched(7, batch)

        first, second, launch = self.lines
        fields = fields_of(first)
        self.assertEqual(
            {k: fields[k] for k in ("reason", "end", "passes", "ms", "pre_ms")},
            dict(
                reason="mem_load_back_budget",
                end="change",
                passes="3",
                ms="300.0",
                pre_ms="120.0",
            ),
        )
        self.assertEqual(
            {k: fields[k] for k in ("mb", "rid", "blk", "m", "isl", "new", "chip")},
            dict(
                mb="5",
                rid="r-head",
                blk="queue",
                m="1",
                isl="262144",
                new="8192",
                chip="211000",
            ),
        )
        self.assertEqual(fields["host"], "42952")
        self.assertEqual(
            {k: fields[k] for k in ("pfree", "pevict", "plock", "pcap")},
            dict(pfree="120000", pevict="701760", plock="1985280", pcap="2807040"),
        )
        self.assertEqual(
            {k: fields[k] for k in ("run", "runcap", "xfer", "held", "bootq", "q")},
            dict(run="24", runcap="32", xfer="6", held="0", bootq="2", q="1"),
        )
        self.assertEqual(
            (fields["infl"], fields["lim"], fields["remchunk"]), ("1", "4096", "8192")
        )
        fields = fields_of(second)
        # 24 of the 32 the cap allows run and 18 rows are free; the
        # micro-batch has no room (pp_max_micro_batch_size 0).
        self.assertEqual(
            {k: fields[k] for k in ("reason", "end", "passes", "ms", "blk", "m")},
            dict(
                reason="mb_rows_full",
                end="launch",
                passes="1",
                ms="50.0",
                blk="head",
                m="0",
            ),
        )
        fields = fields_of(launch)
        self.assertEqual(fields["empty"], "4")
        self.assertEqual(fields["why"], "mem_load_back_budget:3,mb_rows_full:1")
        self._check_lines()

    def test_running_cap_is_named_when_it_is_the_term_at_its_limit(self):
        sched = _scheduler(self.clock, [_Req("r", 10)], rows_used=32, transferring=6)
        diag = self._diag(sched)
        self.lines.clear()
        with get_context().override_server_args(pp_max_micro_batch_size=64):
            diag.stop_rows(0, None)
        diag.formed(0, None)
        diag.formed(1, ScheduleBatch(reqs=[]))
        self.assertEqual(fields_of(self.lines[0])["reason"], "running_cap")

    def test_a_stall_that_lasts_is_written_every_tick(self):
        sched = _scheduler(self.clock, [_Req("r", 10)])
        diag = self._diag(sched)
        self.lines.clear()
        for _ in range(20):
            diag.stop(pp_form_diag.PAUSED)
            diag.formed(0, None)
            self.clock.advance(125)  # exact in binary: 8 passes a second
        ticks = [fields_of(line) for line in self.lines]
        self.assertEqual([tick["end"] for tick in ticks], ["tick", "tick"])
        self.assertEqual([tick["passes"] for tick in ticks], ["9", "17"])
        self.assertEqual([tick["ms"] for tick in ticks], ["1000.0", "2000.0"])
        self._check_lines()

    def test_an_empty_queue_is_not_a_stall(self):
        sched = _scheduler(self.clock, [])
        diag = self._diag(sched)
        self.lines.clear()
        for _ in range(3):
            diag.stop(pp_form_diag.BATCH_FULL)
            diag.formed(0, None)
            self.clock.advance(2000)
        self.assertEqual(self.lines, [])

    def test_a_parked_chunk_is_the_blocker_without_a_queue(self):
        sched = _scheduler(self.clock, [])
        sched.chunked_req = _Req("r-chunk", isl=300000, chip=120000)
        diag = self._diag(sched)
        self.lines.clear()
        diag.stop(
            pp_form_diag.chunk_parked_reason(SimpleNamespace(chunked_req_waits=True)),
            sched.chunked_req,
            None,
            True,
        )
        diag.formed(2, None)
        sched.chunked_req = None
        diag.formed(3, None)
        fields = fields_of(self.lines[0])
        self.assertEqual(
            {k: fields[k] for k in ("reason", "end", "rid", "blk", "new", "q")},
            dict(
                reason="chunk_no_memory",
                end="drained",
                rid="r-chunk",
                blk="chunk",
                new="180000",
                q="0",
            ),
        )
        self._check_lines()

    def test_release_line_splits_the_hold_at_the_consensus(self):
        sched = _scheduler(self.clock)
        diag = self._diag(sched)
        self.lines.clear()
        votes = sched._pp_transfer_votes
        ok, aborted = _Req("r-ok"), _Req("r-" + "x" * 80)
        ok.pp_transfer_vote_id, aborted.pp_transfer_vote_id = 7, 8
        aborted.finished_reason = FINISH_ABORT("gone")
        ok.time_stats.prefill_transfer_queue_entry_time = self.clock.now
        aborted.time_stats.prefill_transfer_queue_entry_time = self.clock.now

        self.clock.advance(12)
        votes.own[7] = 0
        diag.votes_polled(votes, [7, 8])
        diag.consensus_formed({})
        self.clock.advance(70)
        votes.peer_put[7] = self.clock.now  # the last stage's vote arrives
        self.clock.advance(140)
        diag.votes_polled(votes, [7, 8])  # the first vote's time stays
        diag.consensus_formed({7: False, 8: True})
        self.clock.advance(1)
        ok.time_stats.completion_time = self.clock.now
        aborted.time_stats.completion_time = self.clock.now
        diag.released([ok, aborted], {7: False, 8: True})

        first, second = (fields_of(line) for line in self.lines)
        self.assertEqual(
            first,
            dict(
                rid="r-ok",
                vote="7",
                ok="1",
                res_own_ms="12.0",
                res_all_ms="82.0",
                all_seen_ms="140.0",
                res_seen_ms="222.0",
                seen_rel_ms="1.0",
                hold_ms="223.0",
            ),
        )
        # This stage never voted on it and no peer vote was stamped.
        self.assertEqual(
            {k: second[k] for k in ("ok", "res_own_ms", "res_all_ms", "all_seen_ms")},
            dict(ok="0", res_own_ms="-1", res_all_ms="-1", all_seen_ms="-1"),
        )
        self.assertEqual(second["res_seen_ms"], "222.0")
        self.assertEqual(len(second["rid"]), 48)
        self.assertEqual((diag._own_vote, diag._consensus), ({}, {}))
        self._check_lines()

    def test_a_failing_read_stops_the_lines_and_not_the_loop(self):
        sched = _scheduler(self.clock, [_Req("r", 10)])
        diag = self._diag(sched)
        self.lines.clear()
        del sched.pool_stats_observer
        for _ in range(3):
            diag.stop(pp_form_diag.PAUSED)
            diag.formed(0, None)
        diag.launched(0, ScheduleBatch(reqs=[]))
        (line,) = self.lines
        self.assertTrue(line.startswith("PPFORM error exc=AttributeError"))
        self._check_lines()


class _NoAttributes:
    """A scheduler nothing may be read from."""

    def __getattr__(self, name):
        raise AssertionError(f"read {name} with the env off")


class TestPPFormEnv(CustomTestCase):
    def test_off_by_default(self):
        self.assertFalse(envs.SGLANG_PP_PREFILL_FORM_DIAG.get())
        self.assertIsNone(SchedulerPPMixin._pp_form_diag)
        self.assertIsNone(Scheduler.__new__(Scheduler)._pp_form_diag)

    def test_off_builds_nothing_and_writes_nothing(self):
        with envs.SGLANG_PP_PREFILL_FORM_DIAG.override(False):
            with self.assertNoLogs(pp_form_diag.logger, level="DEBUG"):
                self.assertIsNone(
                    pp_form_diag.maybe_create_pp_form_diag(_NoAttributes())
                )

    def test_on_only_on_the_first_stage_attention_rank_0(self):
        clock = _Clock()
        cases = [
            (True, 0, 0, True),
            (False, 0, 0, False),
            (True, 1, 0, False),
            (True, 0, 1, False),
        ]
        for first, attn_tp_rank, attn_cp_rank, built in cases:
            with self.subTest(first=first, tp=attn_tp_rank, cp=attn_cp_rank):
                sched = _scheduler(clock)
                sched.pp_group.is_first_rank = first
                match_prefix = sched.tree_cache.match_prefix
                with (
                    envs.SGLANG_PP_PREFILL_FORM_DIAG.override(True),
                    get_parallel().override(
                        attn_tp_rank=attn_tp_rank, attn_cp_rank=attn_cp_rank
                    ),
                    self.assertLogs(pp_form_diag.logger, level="INFO") as logs,
                ):
                    diag = pp_form_diag.maybe_create_pp_form_diag(sched)
                    # assertLogs needs one line on the ranks that write none.
                    pp_form_diag.logger.info("end")
                self.assertEqual(diag is not None, built)
                self.assertEqual(len(logs.output), 2 if built else 1)
                # Nothing is wrapped on a rank that builds none.
                self.assertEqual(
                    sched.tree_cache.match_prefix == match_prefix, not built
                )
                if built:
                    self.assertRegex(logs.records[0].getMessage(), LINE)


class TestPeerVoteStamps(CustomTestCase):
    """The first stage's vote store stamps the other stages' votes only once
    the diag asks."""

    def _store(self):
        store = PPConsensusStore.__new__(PPConsensusStore)
        store._pp_size = 8
        store._pp_rank = 0
        store._local_map = {}
        store._peer_map = {}
        store._cache_lock = threading.Lock()
        store._peer_put_times = None
        return store

    def _put(self, store, rank: int, key: int, value: int = 0) -> None:
        op = pp_consensus_store._ReplicationOp(kind=1, rank=rank, key=key, value=value)
        store._socket = SimpleNamespace(
            recv=lambda: pp_consensus_store._encoder.encode(op)
        )
        store._recv_once()

    def test_no_stamp_until_asked(self):
        store = self._store()
        self._put(store, 1, 7)
        self.assertIsNone(store._peer_put_times)
        self.assertIsNone(store.pop_last_peer_put_time(7))
        self.assertEqual(store.collect(7)[1], 0)

    def test_latest_peer_put_is_stamped_and_popped_once(self):
        store = self._store()
        store.track_peer_put_times()
        before = time.perf_counter()
        self._put(store, 1, 7)
        first = store._peer_put_times[7]
        self._put(store, 7, 7, 1)
        self._put(store, 2, 8)
        stamp = store.pop_last_peer_put_time(7)
        self.assertGreaterEqual(stamp, first)
        self.assertGreaterEqual(first, before)
        self.assertIsNone(store.pop_last_peer_put_time(7))
        self.assertEqual(list(store._peer_put_times), [8])
        # The votes themselves are stored as without the stamps.
        self.assertEqual(store.collect(7), [None, 0, None, None, None, None, None, 1])

    def test_stamps_nobody_pops_are_bounded(self):
        store = self._store()
        store.track_peer_put_times()
        with patch.object(pp_consensus_store, "_MAX_PEER_PUT_TIMES", 3):
            for key in range(5):
                self._put(store, 1, key)
        self.assertEqual(sorted(store._peer_put_times), [3, 4])


class TestPPFormSchedulerHooks(CustomTestCase):
    """`Scheduler._get_new_batch_prefill_raw` tells the exit it takes, and
    only to a diag."""

    def _scheduler(self, clock, *, running_rows: int):
        s = Scheduler.__new__(Scheduler)
        s.grammar_manager = SimpleNamespace(has_waiting_grammars=lambda: False)
        s.enable_priority_preemption = False
        s.is_hybrid_swa = False
        s.waiting_queue = IndexedReqList(ListKind.WAITING)
        move([_Req("r-head", isl=100)], s.waiting_queue)
        s.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
        s.min_free_slots_delayer = None
        s.pp_prefill_running_cap = 4
        s.disagg_prefill_transfer_queue = [object()] * 3
        s._deferred_chunked_sender_aborts = []
        s.req_to_token_pool = SimpleNamespace(
            size=4, pre_alloc_size=8, available_size=lambda: 12 - running_rows - 3
        )
        s.running_batch = None
        s.beam_coordinator = SimpleNamespace(
            pending_member_rows=lambda batch: 0, pending_member_rows_of=lambda reqs: 0
        )
        s.mbs, s.last_mbs = [None] * 2, [None] * 2
        s.disagg_prefill_bootstrap_queue = SimpleNamespace(queue=[])
        s.pool_stats_observer = _scheduler(clock).pool_stats_observer
        s.scheduler_extension = SimpleNamespace()
        s.get_prefill_adder_class = lambda: PrefillAdder
        s.tree_cache = None
        return s

    def _pass(self, s, running_batch):
        with get_context().override_server_args(pp_max_micro_batch_size=64):
            batch, _ = s._get_new_batch_prefill_raw(None, running_batch)
        self.assertIsNone(batch)

    def test_exits_reach_the_diag(self):
        clock, lines = _Clock(), []
        s = self._scheduler(clock, running_rows=4)
        diag = s._pp_form_diag = PPFormDiag(s, emit=lines.append, clock=clock)
        # The running cap (4) is reached by the 4 requests before their result.
        self._pass(s, ScheduleBatch(reqs=[], batch_is_full=False))
        diag.formed(0, None)
        # A batch left full by an earlier pass.
        self._pass(s, ScheduleBatch(reqs=[_Req("r-run")], batch_is_full=True))
        diag.formed(1, None)
        diag.formed(0, ScheduleBatch(reqs=[]))
        self.assertEqual(
            [fields_of(line)["reason"] for line in lines],
            ["running_cap", "batch_full"],
        )
        fields = fields_of(lines[0])
        self.assertEqual(
            {k: fields[k] for k in ("rid", "blk", "m", "run", "runcap", "xfer")},
            dict(rid="r-head", blk="head", m="0", run="4", runcap="4", xfer="3"),
        )
        for line in lines:
            self.assertRegex(line, LINE)

    def test_no_diag_no_lines(self):
        s = self._scheduler(_Clock(), running_rows=4)
        self.assertIsNone(s._pp_form_diag)
        with self.assertNoLogs(pp_form_diag.logger, level="DEBUG"):
            self._pass(s, ScheduleBatch(reqs=[], batch_is_full=False))
            self._pass(s, ScheduleBatch(reqs=[_Req("r-run")], batch_is_full=True))


if __name__ == "__main__":
    unittest.main()
