"""A pipeline-parallel prefill against a tensor-parallel decode, both ends of
the offload wired as the engines wire them (dram_offload_hooks.py): real radix
caches on every prefill stage, real workers, real raiden channels, and the
hooks the pipeline loop calls. The test moves the messages, runs the ring the
way scheduler_pp_mixin does, and completes the native transfers, which are
doubles."""

import unittest
from array import array
from collections import deque
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.mem_cache.base_prefix_cache import EvictParams
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
import torch

from sglang_tpu.disaggregation.decode_dram_offload import (
    decode_stage_branches,
    dram_offload_hooks,
    radix_host_ops,
    stage_pool_builder,
    stage_prefill_ops,
)
from sglang_tpu.disaggregation.decode_dram_offload.stage_layout_store import (
    StagePoolLayout,
)
from sglang_tpu.disaggregation.raiden.common import _tcp_endpoint
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.testing.decode_dram_offload import (
    FULL,
    HYBRID_PAGE,
    FakeHostTransfer,
    decode_manager,
    full_cache,
    host_hit,
    hybrid_cache,
    insert_tokens,
    prefill_manager,
    pushed_req,
)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

STAGES = 2
LAG = 3
DECODE_PORT = 5555


def _layout(host_pool, *, stage, stages, window=False):
    return StagePoolLayout(stage, stages, (("bfloat16", (1, 2, 64)),), 1024, window)


class _Stage:
    """One stage of the prefill: its cache, manager, bootstrap queue and the
    scheduler surface the hooks read."""

    def __init__(self, index, cache_and_allocator=None, page_size=1):
        self.cache, self.allocator = cache_and_allocator or full_cache(
            kv_size=64, host_capacity=32
        )
        self.mgr = prefill_manager()
        self.mgr.pp_rank, self.mgr.pp_size = index, STAGES
        self.mgr.rank_port = 6000 + index
        self.channel = self.mgr.dram_offload_channel
        self.queue = SimpleNamespace(queue=[])
        self.scheduler = SimpleNamespace(
            tree_cache=self.cache,
            # The engine attaches the extension while it builds the queue.
            disagg_prefill_bootstrap_queue=None,
            waiting_queue=[],
            running_batch=SimpleNamespace(is_empty=lambda: True),
            token_to_kv_pool_allocator=SimpleNamespace(page_size=page_size),
        )
        self.queue.scheduler = self.scheduler
        self.extension = dram_offload_hooks.attach_dram_offload_extension(
            cache=self.cache, channel=self.channel, scheduler=self.scheduler
        )
        self.scheduler.disagg_prefill_bootstrap_queue = self.queue
        self.host = self.extension.push._ctx.host_pool
        self.swa_host = self.extension.push._ctx.swa_host_pool
        self.draft = self.extension.push._draft_pool
        self.draft_swa = self.extension.push._draft_swa_pool
        self.delivered = 0

    @property
    def endpoint(self):
        return _tcp_endpoint(ip=self.mgr.local_ip, port=self.mgr.rank_port)


class _Pair:
    def __init__(
        self,
        test,
        make_cache=None,
        page_size=1,
        draft=False,
        sidecars=None,
        layout=_layout,
        build_pool=lambda layout, pages, device: FakeHostTransfer(),
    ):
        """``sidecars``: cache -> (draft pool, draft window pool) of the stage
        that owns the cache, with the opt-in on; ``layout`` and ``build_pool``
        replace stage_pool_builder's functions of those names."""
        if sidecars is not None:
            patcher = patch.object(
                dram_offload_hooks, "draft_sidecar_host_pools", sidecars
            )
            patcher.start()
            test.addCleanup(patcher.stop)
            allow = tpu_envs.SGLANG_PD_OFFLOAD_ALLOW_DRAFT.override(True)
            allow.__enter__()
            test.addCleanup(allow.__exit__, None, None, None)
        if draft:
            # Every stage runs draft layers: a sidecar pool that follows the
            # full-attention pool's page ids.
            patcher = patch.object(
                dram_offload_hooks,
                "draft_sidecar_host_pools",
                lambda cache: (SimpleNamespace(transfer=FakeHostTransfer()), None),
            )
            patcher.start()
            test.addCleanup(patcher.stop)
            allow = tpu_envs.SGLANG_PD_OFFLOAD_ALLOW_DRAFT.override(True)
            allow.__enter__()
            test.addCleanup(allow.__exit__, None, None, None)
        # stage_prefill_ops binds the layout function by name at import.
        for owner, target, value in (
            (stage_pool_builder, "stage_pool_layout", layout),
            (stage_prefill_ops, "stage_pool_layout", layout),
            (stage_pool_builder, "build_stage_pool", build_pool),
        ):
            patcher = patch.object(owner, target, value)
            patcher.start()
            test.addCleanup(patcher.stop)
        override = tpu_envs.SGLANG_RAIDEN_PIPELINE_TRANSFER.override(True)
        override.__enter__()
        test.addCleanup(override.__exit__, None, None, None)

        self.stages = [
            _Stage(index, make_cache() if make_cache else None, page_size)
            for index in range(STAGES)
        ]
        self.decode = SimpleNamespace(mgr=decode_manager(), delivered=0)
        mgr = self.decode.mgr
        mgr.attn_tp_size, mgr.rank_port = 1, DECODE_PORT
        self.decode.endpoint = _tcp_endpoint(ip=mgr.local_ip, port=DECODE_PORT)
        self.decode.queue = SimpleNamespace(queue=[], _deferred_releases=[])
        own_pool = SimpleNamespace(
            transfer=SimpleNamespace(
                num_host_pages=64, _device_tensors=[[SimpleNamespace(device="cpu")]]
            )
        )
        self.decode.extension = dram_offload_hooks._stage_decode_extension(
            mgr.dram_offload_channel,
            SimpleNamespace(attn_tp_cpu_group=None),
            own_pool,
            page_size,
            self.decode.queue,
        )
        self.popped = []
        self._ring = deque([None] * LAG)

    # ----- transport -------------------------------------------------------------

    def deliver(self):
        """Hand every message sent since the last call to its endpoint."""
        ends = {stage.endpoint: stage for stage in self.stages}
        ends[self.decode.endpoint] = self.decode
        moved = True
        while moved:
            moved = False
            for end in list(ends.values()):
                calls = end.mgr._send_multipart_locked.call_args_list
                for call in calls[end.delivered :]:
                    ends[call.args[0]].mgr._dispatch(call.args[1])
                    moved = True
                end.delivered = len(calls)

    def decode_asks_for(self, room):
        """The decode's pipeline request for a room reaches every stage."""
        channel = self.decode.mgr.dram_offload_channel
        consumer = dict(
            attn_tp_size=1, attn_tp_rank=0, **channel.pipeline_consumer_fields(room)
        )
        for stage in self.stages:
            stage.channel.on_pipeline_request(room, self.decode.endpoint, consumer)

    # ----- the loops -------------------------------------------------------------

    def ring_step(self, n=1, ready=()):
        """Micro-batch slots of the prefill pipeline: every stage folds its
        ready and failed request ids, and the lists of ``LAG`` slots ago are
        applied by every stage. ``ready``: request ids whose transfer state
        would let them leave bootstrap."""
        for _ in range(n):
            good = bad = None
            for stage in self.stages:
                mine = dram_offload_hooks._get_rids(
                    lambda scheduler, queue: (
                        [
                            r.rid
                            for r in queue
                            if r.rid in ready and self._open(stage, r)
                        ],
                        [],
                    ),
                    stage.scheduler,
                    stage.queue.queue,
                )
                good = mine[0] if good is None else list(set(good) & set(mine[0]))
                bad = mine[1] if bad is None else list(set(bad) | set(mine[1]))
            self._ring.append([good, bad])
            consensus = self._ring.popleft()
            for stage in self.stages:
                if consensus is not None:
                    consensus = dram_offload_hooks._process_bootstrapped_queue(
                        lambda scheduler, rids, stage=stage: self._process(stage, rids),
                        stage.scheduler,
                        consensus,
                    )
            self.deliver()

    @staticmethod
    def _open(stage, req):
        with stage.channel._lock:
            return not stage.channel.prefix_pull_open_locked(req.bootstrap_room)

    def _process(self, stage, rids):
        """scheduler.process_bootstrapped_queue: pop by consensus, pass on
        the popped request ids."""

        def pop(queue, *, pp_good_rids, pp_bad_rids, return_failed_reqs=True):
            good = [r for r in queue.queue if r.rid in pp_good_rids]
            queue.queue[:] = [r for r in queue.queue if r.rid not in pp_good_rids]
            return good, []

        good, _ = dram_offload_hooks._pop_bootstrapped(
            pop, stage.queue, pp_good_rids=rids[0], pp_bad_rids=rids[1]
        )
        if good:
            self.popped.append((stage.mgr.pp_rank, [r.rid for r in good]))
        return [[r.rid for r in good], []]

    def decode_step(self, rounds=1):
        for _ in range(rounds * decode_stage_branches._CADENCE):
            self.decode.extension.source.settle_offers()
            self.decode.extension.landing.advance()
        self.deliver()

    # ----- shortcuts ---------------------------------------------------------------

    def request(self, room, tokens):
        reqs = []
        for stage in self.stages:
            req = pushed_req(room=room, tokens=tokens)
            req.rid = f"rid-{room}"
            stage.queue.queue.append(req)
            # As the request's sender does: the room is live on this stage.
            stage.mgr.request_status[room] = "bootstrapping"
            reqs.append(req)
        return reqs

    def stage_transfers(self, status):
        for stage in self.stages:
            stage.host.transfer.complete(status)
            if stage.swa_host is not None:
                stage.swa_host.transfer.complete(status)
            if stage.draft is not None:
                stage.draft.transfer.complete(status)
            if stage.draft_swa is not None:
                stage.draft_swa.transfer.complete(status)

    def decode_transfers(self, status):
        for transfer in self.decode.extension.landing._pools._pools.values():
            transfer.complete(status)

    def holds(self):
        check = dram_offload_hooks._holds_host_pages_outside_tree
        return [check(s.extension) for s in self.stages], check(self.decode.extension)


class TestPipelinePrefillAgainstTensorParallelDecode(CustomTestCase):
    SESSION = list(range(100, 116))

    def _serve_and_push(self, pair):
        """The prefill serves the session to the decode, holds it in host
        RAM, and pushes it under host pressure."""
        for stage in pair.stages:
            insert_tokens(stage.cache, stage.allocator, self.SESSION)
        pair.request(1, self.SESSION)
        pair.decode_asks_for(1)
        pair.ring_step(LAG + 2, ready={"rid-1"})
        self.assertEqual(sorted(pair.popped), [(0, ["rid-1"]), (1, ["rid-1"])])
        for stage in pair.stages:
            stage.cache.evict(EvictParams(num_tokens=16))
            self.assertEqual(host_hit(stage.cache, self.SESSION), 16)
            stage.scheduler.waiting_queue.append("serving")
        # Every stage proposes the branch, then all begin the push.
        pair.ring_step(LAG + 2)
        self.assertEqual(
            [s.extension.workers.push.stats["started"] for s in pair.stages], [1, 1]
        )
        pair.decode_step()

    def test_a_cold_branch_is_pushed_stage_by_stage_and_recalled(self):
        pair = _Pair(self)
        self._serve_and_push(pair)
        landing = pair.decode.extension.landing
        # One pool per stage, each reading that stage's pages into the same ids.
        self.assertEqual(
            sorted(landing._pools._pools), [(0, False, False), (1, False, False)]
        )
        for index, stage in enumerate(pair.stages):
            (read,) = landing._pools.transfer(index).reads.values()
            (registered,) = stage.host.transfer.registrations.values()
            self.assertEqual(read["remote_block_ids"], registered[1])
            self.assertEqual(read["local_block_ids"], list(range(16)))
        self.assertEqual(pair.holds(), ([True, True], True))

        pair.decode_transfers("received")
        pair.stage_transfers("sent")
        pair.decode_step()
        self.assertEqual(landing.store.used_pages, 16)
        pair.ring_step(LAG + 2)
        for stage in pair.stages:
            self.assertEqual(stage.extension.workers.push.stats["stored"], 1)
            stage.cache.evict_host(16, FULL)
            self.assertEqual(host_hit(stage.cache, self.SESSION), 0)
        self.assertEqual(pair.holds(), ([False, False], False))

        # The session returns. The decode matches it in the stage-layout
        # index and names the pages in its request to every stage.
        tokens = self.SESSION + [1, 2, 3, 4]
        reqs = pair.request(7, tokens)
        decode_req = SimpleNamespace(req=reqs[0])
        pair.decode.queue.queue.append(decode_req)
        pair.decode.extension.source.offer_stage_prefix(
            room=7, tokens=tokens[:-1], scope=(None, None)
        )
        pair.decode_asks_for(7)
        # The room stays in bootstrap while the recall is open.
        pair.ring_step(2 * LAG + 4, ready={"rid-7"})
        self.assertNotIn((0, ["rid-7"]), pair.popped)
        for index, stage in enumerate(pair.stages):
            (read,) = stage.host.transfer.reads.values()
            self.assertEqual(read["remote_block_ids"], list(range(16)))
            registered = landing._pools.transfer(index).registrations
            self.assertEqual([r[1] for r in registered.values()], [list(range(16))])
        pair.stage_transfers("received")
        pair.decode_transfers("sent")
        pair.ring_step(2 * LAG + 4, ready={"rid-7"})
        for stage in pair.stages:
            self.assertEqual(host_hit(stage.cache, self.SESSION), 16)
            self.assertEqual(stage.extension.workers.recall.stats["pulled_pages"], 16)
        self.assertIn((0, ["rid-7"]), pair.popped)
        self.assertIn((1, ["rid-7"]), pair.popped)

        # The decode's pin goes once the request left its queues.
        self.assertTrue(pair.holds()[1])
        pair.decode.queue.queue.clear()
        pair.decode_step()
        self.assertEqual(pair.holds(), ([False, False], False))
        # What was just recalled is not pushed back at that length.
        pair.ring_step(LAG + 3)
        self.assertEqual(
            [s.extension.workers.push.stats["started"] for s in pair.stages], [1, 1]
        )

    def test_a_recall_reads_only_the_pages_past_what_the_stages_hold(self):
        """A returning session whose first half is still in the prefill's host
        pool: the stages keep it and read the second half. Reading the whole
        offer took host room for all of it and evicted other sessions for
        pages that were already there."""
        pair = _Pair(self)
        self._serve_and_push(pair)
        landing = pair.decode.extension.landing
        pair.decode_transfers("received")
        pair.stage_transfers("sent")
        pair.decode_step()
        pair.ring_step(LAG + 2)
        half = self.SESSION[:8]
        for stage in pair.stages:
            stage.cache.evict_host(16, FULL)
            insert_tokens(stage.cache, stage.allocator, half)
            stage.cache.evict(EvictParams(num_tokens=8))
            self.assertEqual(host_hit(stage.cache, half), 8)
            self.assertEqual(host_hit(stage.cache, self.SESSION), 8)
        free = [stage.host.available_size() for stage in pair.stages]

        tokens = self.SESSION + [1, 2, 3, 4]
        pair.request(7, tokens)
        pair.decode.extension.source.offer_stage_prefix(
            room=7, tokens=tokens[:-1], scope=(None, None)
        )
        pair.decode_asks_for(7)
        pair.ring_step(2 * LAG + 4, ready={"rid-7"})
        for index, stage in enumerate(pair.stages):
            (read,) = stage.host.transfer.reads.values()
            self.assertEqual(read["remote_block_ids"], list(range(8, 16)))
            registered = landing._pools.transfer(index).registrations
            self.assertEqual([r[1] for r in registered.values()], [list(range(8, 16))])
            # Room was made for the eight pages read, not for sixteen.
            self.assertEqual(stage.host.available_size(), free[index] - 8)
        pair.stage_transfers("received")
        pair.decode_transfers("sent")
        pair.ring_step(2 * LAG + 4, ready={"rid-7"})
        for index, stage in enumerate(pair.stages):
            self.assertEqual(host_hit(stage.cache, self.SESSION), 16)
            stats = stage.extension.workers.recall.stats
            self.assertEqual((stats["pulled_pages"], stats["kept_pages"]), (8, 8))
            self.assertEqual(stage.host.available_size(), free[index] - 8)
            self.assertEqual(stage.extension.recall._pulls, {})
        self.assertIn((0, ["rid-7"]), pair.popped)
        # The kept half is locked only for the pull: once the request left
        # the queue the whole session can be evicted again.
        for index, stage in enumerate(pair.stages):
            stage.queue.queue.clear()
        pair.ring_step(LAG + 2)
        for index, stage in enumerate(pair.stages):
            stage.cache.evict_host(16, FULL)
            self.assertEqual(host_hit(stage.cache, self.SESSION), 0)
            self.assertEqual(stage.host.available_size(), free[index] + 8)

    def test_a_kept_prefix_evicted_before_the_pull_starts_gives_it_up(self):
        """The stages vote what they hold a loop before they act on it. A
        stage that lost the prefix in between cannot join the read at the
        agreed page, so no stage pulls and the prefill computes the prompt."""
        pair = _Pair(self)
        self._serve_and_push(pair)
        pair.decode_transfers("received")
        pair.stage_transfers("sent")
        pair.decode_step()
        pair.ring_step(LAG + 2)
        half = self.SESSION[:8]
        for stage in pair.stages:
            stage.cache.evict_host(16, FULL)
            insert_tokens(stage.cache, stage.allocator, half)
            stage.cache.evict(EvictParams(num_tokens=8))
        free = [stage.host.available_size() for stage in pair.stages]
        ops = pair.stages[1].extension.recall
        real = stage_prefill_ops.host_backed_prefix
        calls = {"n": 0}

        def lost_on_second_look(cache, key, num_tokens, page_size):
            # The vote sees the prefix; the start, on stage 1, does not.
            calls["n"] += cache is ops._ctx.cache
            if cache is ops._ctx.cache and calls["n"] > 1:
                return cache.tree_core.root_node, 0, []
            return real(cache, key, num_tokens, page_size)

        with patch.object(stage_prefill_ops, "host_backed_prefix", lost_on_second_look):
            tokens = self.SESSION + [1, 2, 3, 4]
            pair.request(7, tokens)
            pair.decode.extension.source.offer_stage_prefix(
                room=7, tokens=tokens[:-1], scope=(None, None)
            )
            pair.decode_asks_for(7)
            pair.ring_step(2 * LAG + 4, ready={"rid-7"})
            pair.stage_transfers("failed")
            pair.decode_transfers("failed")
            pair.ring_step(2 * LAG + 4, ready={"rid-7"})
        self.assertEqual(ops.stats["held_lost"], 1)
        for index, stage in enumerate(pair.stages):
            self.assertEqual(stage.extension.workers.recall.stats["pulls"], 0)
            self.assertEqual(stage.extension.recall._pulls, {})
            self.assertEqual(stage.host.available_size(), free[index])
            self.assertEqual(host_hit(stage.cache, self.SESSION), 8)
        self.assertIn((0, ["rid-7"]), pair.popped)

    def test_a_branch_is_walked_once_to_propose_it_and_never_once_pushed(self):
        """A stage looks for a branch to push in every slot while its host
        pool is full. Listing a long branch's tokens each time (a million for
        an agentic prompt) would stall the pipeline: a candidate is hashed
        once, and a leaf already pushed at its length costs no token walk."""
        pair = _Pair(self)
        with patch.object(
            stage_prefill_ops, "path_tokens", wraps=stage_prefill_ops.path_tokens
        ) as walked:
            self._serve_and_push(pair)
            # Per stage: the manifest of the proposal, cast over several
            # slots, and the tokens the push sends.
            self.assertEqual(walked.call_count, 2 * STAGES)
            pair.decode_transfers("received")
            pair.stage_transfers("sent")
            pair.decode_step()
            pair.ring_step(LAG + 2)
            walked.reset_mock()
            for stage in pair.stages:
                self.assertTrue(stage.extension.push._under_host_pressure())
            pair.ring_step(LAG + 3)
            walked.assert_not_called()
        self.assertEqual(
            [s.extension.workers.push.stats["started"] for s in pair.stages], [1, 1]
        )

    def test_a_decode_without_the_switch_is_served_and_pushed_nothing(self):
        """Its pipeline request names no offload: the stages record no peer
        for the room, so no branch it served is ever routed to it."""
        pair = _Pair(self)
        for stage in pair.stages:
            insert_tokens(stage.cache, stage.allocator, self.SESSION)
        pair.request(1, self.SESSION)
        with self.assertLogs(
            "sglang_tpu.disaggregation.raiden.conn", level="WARNING"
        ) as logs:
            for stage in pair.stages:
                stage.channel.on_pipeline_request(
                    1, pair.decode.endpoint, dict(attn_tp_size=1, attn_tp_rank=0)
                )
        # Said once per stage, not once per request.
        self.assertEqual(len(logs.output), STAGES)
        self.assertIn("runs without SGLANG_ENABLE_PREFILL_KV_OFFLOAD", logs.output[0])
        pair.ring_step(LAG + 2, ready={"rid-1"})
        self.assertEqual(sorted(pair.popped), [(0, ["rid-1"]), (1, ["rid-1"])])
        for stage in pair.stages:
            stage.cache.evict(EvictParams(num_tokens=16))
            stage.scheduler.waiting_queue.append("serving")
            self.assertIsNone(stage.channel.stage_decode_peers(1))
        pair.ring_step(2 * LAG + 4)
        self.assertEqual(
            [s.extension.workers.push.stats["started"] for s in pair.stages], [0, 0]
        )

    def test_the_free_room_at_which_pushes_start_can_be_set(self):
        pair = _Pair(self)
        push = pair.stages[0].extension.push
        insert_tokens(pair.stages[0].cache, pair.stages[0].allocator, self.SESSION)
        pair.stages[0].cache.evict(EvictParams(num_tokens=16))
        self.assertEqual(pair.stages[0].host.available_size(), 16)
        # The default: fewer than 65536 tokens free.
        self.assertTrue(push._under_host_pressure())
        with tpu_envs.SGLANG_PD_OFFLOAD_PUSH_FREE_TOKENS.override(16):
            self.assertFalse(push._under_host_pressure())
        with tpu_envs.SGLANG_PD_OFFLOAD_PUSH_FREE_TOKENS.override(17):
            self.assertTrue(push._under_host_pressure())

    def test_only_the_branches_eviction_takes_next_are_pushed_when_bounded(self):
        """A host pool that stays full is under pressure all the time. With no
        bound a stage pushes every branch, the session it just served too, and
        the decode's store fills with what the prefill still holds. Bounded,
        the coldest branches are pushed and the rest wait until those left."""
        pair = _Pair(self)
        old, new = list(range(200, 208)), list(range(300, 308))
        for room, tokens in ((1, old), (2, new)):
            for stage in pair.stages:
                insert_tokens(stage.cache, stage.allocator, tokens)
            pair.request(room, tokens)
            pair.decode_asks_for(room)
            pair.ring_step(LAG + 2, ready={f"rid-{room}"})
        leaves = []
        for stage in pair.stages:
            stage.cache.evict(EvictParams(num_tokens=16))
            self.assertEqual(host_hit(stage.cache, old), 8)
            self.assertEqual(host_hit(stage.cache, new), 8)
            stage.scheduler.waiting_queue.append("serving")
            push = stage.extension.push
            by_len = sorted(push._routes, key=lambda node: node.last_access_time)
            self.assertEqual(len(by_len), 2)
            leaves.append(by_len)
        for stage, (cold, hot) in zip(pair.stages, leaves):
            push = stage.extension.push
            self.assertTrue(push._under_host_pressure())
            with tpu_envs.SGLANG_PD_OFFLOAD_PUSH_AHEAD_TOKENS.override(8):
                self.assertIs(push.pick()[1].leaf, cold)
                # Stored, it waits as the next victim and fills the bound.
                push._pushed_len[cold] = 8
                self.assertIsNone(push.pick())
            # Unbounded, the session served last is pushed next.
            self.assertIs(push.pick()[1].leaf, hot)
            with tpu_envs.SGLANG_PD_OFFLOAD_PUSH_AHEAD_TOKENS.override(9):
                self.assertIs(push.pick()[1].leaf, hot)
            # Once eviction took the stored branch the next one is in reach.
            stage.cache.evict_host(8, FULL)
            self.assertEqual(host_hit(stage.cache, old), 0)
            with tpu_envs.SGLANG_PD_OFFLOAD_PUSH_AHEAD_TOKENS.override(8):
                self.assertIs(push.pick()[1].leaf, hot)

    def test_a_recall_that_fails_on_one_stage_is_given_up_by_all(self):
        pair = _Pair(self)
        self._serve_and_push(pair)
        pair.decode_transfers("received")
        pair.stage_transfers("sent")
        pair.decode_step()
        pair.ring_step(LAG + 2)
        for stage in pair.stages:
            stage.cache.evict_host(16, FULL)
        free = [stage.host.available_size() for stage in pair.stages]
        tokens = self.SESSION + [1, 2, 3, 4]
        pair.request(7, tokens)
        pair.decode.extension.source.offer_stage_prefix(
            room=7, tokens=tokens[:-1], scope=(None, None)
        )
        pair.decode_asks_for(7)
        pair.ring_step(2 * LAG + 4, ready={"rid-7"})
        pair.stages[0].host.transfer.complete("received")
        pair.stages[1].host.transfer.complete("failed")
        pair.decode_transfers("sent")
        pair.ring_step(2 * LAG + 4, ready={"rid-7"})
        for stage, was_free in zip(pair.stages, free):
            self.assertEqual(host_hit(stage.cache, self.SESSION), 0)
            self.assertEqual(stage.host.available_size(), was_free)
            self.assertEqual(stage.extension.workers.recall.stats["failed"], 1)
        # The prefill computes the prompt: the request leaves bootstrap.
        self.assertIn((0, ["rid-7"]), pair.popped)

    def _stored_then_returning(self, pair, *, evict=True):
        """The branch is stored on the decode; its session returns as room 7."""
        self._serve_and_push(pair)
        pair.decode_transfers("received")
        pair.stage_transfers("sent")
        pair.decode_step()
        pair.ring_step(LAG + 2)
        if evict:
            for stage in pair.stages:
                stage.cache.evict_host(16, FULL)
        tokens = self.SESSION + [1, 2, 3, 4]
        pair.request(7, tokens)
        pair.decode.extension.source.offer_stage_prefix(
            room=7, tokens=tokens[:-1], scope=(None, None)
        )
        pair.decode_asks_for(7)

    def test_a_request_that_leaves_during_its_recall_frees_the_landing(self):
        pair = _Pair(self)
        self._stored_then_returning(pair)
        free = [stage.host.available_size() for stage in pair.stages]
        pair.ring_step(2 * LAG + 4, ready={"rid-7"})
        self.assertTrue(all(s.extension.recall._pulls for s in pair.stages))
        # The request is dropped on every stage in the same slot (an abort).
        for stage in pair.stages:
            stage.queue.queue.clear()
        pair.stage_transfers("received")
        pair.decode_transfers("sent")
        pair.ring_step(2 * LAG + 4)
        for stage, was_free in zip(pair.stages, free):
            self.assertEqual(host_hit(stage.cache, self.SESSION), 0)
            self.assertEqual(stage.host.available_size(), was_free)
            self.assertEqual(stage.extension.recall._pins, {})
        self.assertEqual(pair.holds()[0], [False, False])

    def test_no_stage_pulls_what_every_stage_still_holds(self):
        pair = _Pair(self)
        self._stored_then_returning(pair, evict=False)
        # Offer, then who lacks it, then the request's own bootstrap vote.
        pair.ring_step(3 * LAG + 4, ready={"rid-7"})
        for stage in pair.stages:
            self.assertEqual(stage.host.transfer.reads, {})
            self.assertEqual(stage.extension.workers.recall.stats["held"], 1)
        self.assertIn((0, ["rid-7"]), pair.popped)

    def test_the_decodes_answer_decides_a_push_whose_registration_went_unread(self):
        """The decode reads only the pages it does not hold yet. A stage's
        registration it had no use for ends at the native deadline, reported
        as failed, on a branch the decode stored (seen live on a hybrid model:
        three stored branches were counted as declined)."""
        pair = _Pair(self)
        self._serve_and_push(pair)
        pair.decode_transfers("received")
        pair.stage_transfers("failed")
        pair.decode_step()
        pair.ring_step(LAG + 2)
        for stage in pair.stages:
            self.assertEqual(stage.extension.workers.push.stats["stored"], 1)
        self.assertEqual(pair.decode.extension.landing.store.used_pages, 16)
        self.assertEqual(pair.holds(), ([False, False], False))

    @staticmethod
    def _path_stamps(stage):
        """Access stamps of the stage's one cached path, root side first."""
        stamps, node = [], stage.cache.tree_core.root_node
        while node.children:
            (node,) = node.children.values()
            stamps.append(node.last_access_time)
        return stamps

    def test_a_stored_branch_is_the_next_eviction_victim_on_every_stage(self):
        """Once the decode holds a branch, the stage's own copy must leave
        first. Kept at its live stamp it stayed as long as any other session,
        and the decode's store repeated the prefill's pool instead of
        extending it (seen live: 79% of the decode's offers were for prefixes
        the prefill still held)."""
        pair = _Pair(self)
        self._serve_and_push(pair)
        live = [self._path_stamps(stage) for stage in pair.stages]
        self.assertTrue(all(stamp >= 0 for stamps in live for stamp in stamps))
        pair.decode_transfers("received")
        pair.stage_transfers("sent")
        pair.decode_step()
        pair.ring_step(LAG + 2)
        marked = [self._path_stamps(stage) for stage in pair.stages]
        # Older than any live node, no ties, and the same on every stage.
        self.assertTrue(all(stamp < 0 for stamp in marked[0]))
        self.assertEqual(len(set(marked[0])), len(marked[0]))
        self.assertEqual(marked[0], marked[1])
        # The session returns: its request stamps the branch live again.
        tokens = self.SESSION + [1, 2, 3, 4]
        for stage in pair.stages:
            stage.cache.match_prefix(
                stage_prefill_ops.MatchPrefixParams(
                    key=RadixKey(array("q", tokens), extra_key=None)
                )
            )
            self.assertTrue(all(stamp >= 0 for stamp in self._path_stamps(stage)))

    def test_a_declined_branch_keeps_its_place_in_the_eviction_order(self):
        pair = _Pair(self)
        self._serve_and_push(pair)
        live = [self._path_stamps(stage) for stage in pair.stages]
        pair.decode_transfers("failed")
        pair.stage_transfers("failed")
        pair.decode_step()
        pair.ring_step(LAG + 2)
        self.assertEqual([self._path_stamps(stage) for stage in pair.stages], live)

    def test_a_push_the_decode_cannot_store_is_declined_on_every_stage(self):
        pair = _Pair(self)
        self._serve_and_push(pair)
        pair.decode_transfers("failed")
        pair.stage_transfers("failed")
        pair.decode_step()
        pair.ring_step(LAG + 2)
        for stage in pair.stages:
            self.assertEqual(stage.extension.workers.push.stats["declined"], 1)
        self.assertEqual(pair.decode.extension.landing.store.used_pages, 0)
        self.assertEqual(pair.holds(), ([False, False], False))


class TestHybridWindowTravelsStageByStage(CustomTestCase):
    """A hybrid sliding-window model: every stage pushes and recalls the
    window that ends where the branch ends, through its own SWA host pool and
    the decode's window pool of that stage."""

    def test_a_hybrid_branch_is_pushed_and_recalled_with_its_window(self):
        page, window = HYBRID_PAGE, 2 * HYBRID_PAGE
        pair = _Pair(self, lambda: hybrid_cache(window=window), page_size=page)
        session = list(range(4 * page))
        for stage in pair.stages:
            radix_host_ops.insert_host_prefix(
                stage.cache,
                RadixKey(array("q", session)),
                stage.host.alloc(len(session)),
                page,
                swa_indices=stage.swa_host.alloc(window),
            )
            stage.scheduler.waiting_queue.append("serving")
        pair.request(1, session)
        pair.decode_asks_for(1)
        pair.ring_step(2 * LAG + 4, ready={"rid-1"})
        pair.decode_step()
        landing = pair.decode.extension.landing
        self.assertEqual(
            sorted(landing._pools._pools),
            [(0, False, False), (0, True, False), (1, False, False), (1, True, False)],
        )
        for index in range(STAGES):
            (full,) = landing._pools.transfer(index).reads.values()
            (swa,) = landing._pools.transfer(index, swa=True).reads.values()
            self.assertEqual(
                (len(full["remote_block_ids"]), len(swa["remote_block_ids"])), (4, 2)
            )
            self.assertEqual(
                (full["local_block_ids"], swa["local_block_ids"]),
                ([0, 1, 2, 3], [0, 1]),
            )
        pair.decode_transfers("received")
        pair.stage_transfers("sent")
        pair.decode_step()
        pair.ring_step(LAG + 2)
        self.assertEqual((landing.store.used_pages, landing.store.used_windows), (4, 1))
        for stage in pair.stages:
            self.assertEqual(stage.extension.workers.push.stats["stored"], 1)
            stage.cache.evict_host(len(session), FULL)
            self.assertEqual(stage.host.used, 0)

        # The session returns one page longer.
        tokens = session + list(range(1000, 1000 + page))
        pair.request(7, tokens)
        pair.decode.extension.source.offer_stage_prefix(
            room=7, tokens=tokens[: 4 * page], scope=(None, None)
        )
        pair.decode_asks_for(7)
        pair.ring_step(2 * LAG + 4, ready={"rid-7"})
        for index, stage in enumerate(pair.stages):
            self.assertEqual(
                sorted(stage.extension.recall._pulls[7].read_ids), ["7#px", "7#pxs"]
            )
            registered = landing._pools.transfer(index, swa=True).registrations
            self.assertEqual([r[1] for r in registered.values()], [[0, 1]])
        pair.stage_transfers("received")
        pair.decode_transfers("sent")
        pair.ring_step(2 * LAG + 4, ready={"rid-7"})
        for stage in pair.stages:
            self.assertEqual(
                (stage.host.used, stage.swa_host.used), (len(session), window)
            )
            self.assertEqual(stage.extension.workers.recall.stats["pulls"], 1)
        self.assertIn((1, ["rid-7"]), pair.popped)


class TestDraftSidecarTravelsWithTheBranch(CustomTestCase):
    """With a draft (opt-in), every stage moves its draft sidecar pool at the
    page ids of the full-attention pages it belongs to."""

    SESSION = list(range(100, 116))

    def _stored(self, pair):
        for stage in pair.stages:
            insert_tokens(stage.cache, stage.allocator, self.SESSION)
        pair.request(1, self.SESSION)
        pair.decode_asks_for(1)
        pair.ring_step(LAG + 2, ready={"rid-1"})
        for stage in pair.stages:
            stage.cache.evict(EvictParams(num_tokens=16))
            stage.scheduler.waiting_queue.append("serving")
        pair.ring_step(LAG + 2)
        pair.decode_step()

    def test_push_and_recall_move_the_sidecar_at_the_same_page_ids(self):
        pair = _Pair(self, draft=True)
        self._stored(pair)
        landing = pair.decode.extension.landing
        self.assertEqual(
            sorted(landing._pools._pools),
            [(0, False, False), (0, False, True), (1, False, False), (1, False, True)],
        )
        for index, stage in enumerate(pair.stages):
            (full,) = stage.host.transfer.registrations.values()
            ((name, draft),) = stage.draft.transfer.registrations.items()
            self.assertTrue(name.endswith(":draft"))
            # Same UUID, same page ids as the full pages.
            self.assertEqual(draft, full)
            (read,) = landing._pools.transfer(index, draft=True).reads.values()
            (source,) = landing._pools.transfer(index).reads.values()
            self.assertEqual(read["remote_block_ids"], full[1])
            self.assertEqual(read["local_block_ids"], source["local_block_ids"])
        pair.decode_transfers("received")
        pair.stage_transfers("sent")
        pair.decode_step()
        pair.ring_step(LAG + 2)
        for stage in pair.stages:
            self.assertEqual(stage.extension.workers.push.stats["stored"], 1)
            stage.cache.evict_host(16, FULL)

        tokens = self.SESSION + [1, 2, 3, 4]
        pair.request(7, tokens)
        pair.decode.extension.source.offer_stage_prefix(
            room=7, tokens=tokens[:-1], scope=(None, None)
        )
        pair.decode_asks_for(7)
        pair.ring_step(2 * LAG + 4, ready={"rid-7"})
        for index, stage in enumerate(pair.stages):
            (full,) = stage.host.transfer.reads.values()
            ((name, draft),) = stage.draft.transfer.reads.items()
            self.assertEqual(name, "7#pxd")
            # The sidecar lands at the host page ids of the landing itself.
            self.assertEqual(draft["local_block_ids"], full["local_block_ids"])
            self.assertEqual(draft["remote_block_ids"], full["remote_block_ids"])
            self.assertEqual(draft["uuid"], full["uuid"])
            registered = landing._pools.transfer(index, draft=True).registrations
            self.assertEqual([r[1] for r in registered.values()], [list(range(16))])
        pair.stage_transfers("received")
        pair.decode_transfers("sent")
        pair.ring_step(2 * LAG + 4, ready={"rid-7"})
        for stage in pair.stages:
            self.assertEqual(host_hit(stage.cache, self.SESSION), 16)
            self.assertEqual(stage.extension.workers.recall.stats["pulls"], 1)

    def test_a_sidecar_read_that_fails_gives_the_recall_up_on_all_stages(self):
        pair = _Pair(self, draft=True)
        self._stored(pair)
        pair.decode_transfers("received")
        pair.stage_transfers("sent")
        pair.decode_step()
        pair.ring_step(LAG + 2)
        for stage in pair.stages:
            stage.cache.evict_host(16, FULL)
        tokens = self.SESSION + [1, 2, 3, 4]
        pair.request(7, tokens)
        pair.decode.extension.source.offer_stage_prefix(
            room=7, tokens=tokens[:-1], scope=(None, None)
        )
        pair.decode_asks_for(7)
        pair.ring_step(2 * LAG + 4, ready={"rid-7"})
        for stage in pair.stages:
            stage.host.transfer.complete("received")
        pair.stages[0].draft.transfer.complete("received")
        pair.stages[1].draft.transfer.complete("failed")
        pair.decode_transfers("sent")
        pair.ring_step(2 * LAG + 4, ready={"rid-7"})
        for stage in pair.stages:
            self.assertEqual(host_hit(stage.cache, self.SESSION), 0)
            self.assertEqual(stage.extension.workers.recall.stats["failed"], 1)

    def test_without_the_opt_in_no_sidecar_is_looked_up(self):
        with patch.object(
            dram_offload_hooks,
            "draft_sidecar_host_pools",
            side_effect=AssertionError("looked up without the opt-in"),
        ):
            pair = _Pair(self)
        self.assertIsNone(pair.stages[0].draft)


class _BytePool(FakeHostTransfer):
    """A host pool whose pages hold bytes: a settled read copies them from the
    pool that registered the pages, so the page ids of a push and of a recall
    are checked end to end. ``tensors`` are its page-major device tensors."""

    by_address: dict = {}

    def __init__(self, name, tensors=()):
        super().__init__()
        self.name = name
        self.address = f"10.0.0.5:{9000 + len(_BytePool.by_address)}"
        _BytePool.by_address[self.address] = self
        self._device_tensors = [[t] for t in tensors]
        self.layer_num = max(1, len(tensors))
        self.generation = 0
        self.blocks = {}
        self._mgr = SimpleNamespace(read_block_bytes=self._read_block_bytes)

    def host_control_address(self, local_ip):
        return self.address

    def _page(self, page):
        fresh = f"{self.name}/{self.generation}/{page}".encode()
        return self.blocks.setdefault(page, fresh)

    def _read_block_bytes(self, layer, page):
        return self._page(page) + bytes([layer])

    def reuse_pages(self):
        """The pool's pages were freed and written by something else."""
        self.generation += 1
        self.blocks.clear()

    def complete(self, status):
        if status == "received":
            for req_id, read in self.reads.items():
                if self.results.get(req_id) is not None:
                    continue
                source = _BytePool.by_address[read["remote_endpoint"]]
                registered = [
                    pages
                    for uuid, pages in source.registrations.values()
                    if uuid == read["uuid"]
                ]
                assert registered, f"{req_id} reads pages {source.name} never registered"
                assert set(read["remote_block_ids"]) <= set(registered[0]), req_id
                for remote, local in zip(
                    read["remote_block_ids"], read["local_block_ids"], strict=True
                ):
                    self.blocks[local] = source._page(remote)
        for req_id in self.results:
            if self.results[req_id] is None:
                self.results[req_id] = status


def _fp8_sal_pages(heads, layers, page):
    """Page-major device tensors of ``layers`` fp8 SEQ_ALONG_LANE layers of
    ``heads`` KV heads (TpuSeqAlongLaneKVPool: [pages, heads * 2,
    head_dim // packing, packing, page_size], head_dim 64, four fp8 per word)."""
    return [
        torch.zeros((1, heads * 2, 16, 4, page), dtype=torch.float8_e4m3fn)
        for _ in range(layers)
    ]


_real_stage_pool_layout = stage_pool_builder.stage_pool_layout


def _layout_of_real_tensors(host_pool, **kwargs):
    """The engine's layout function for pools over real tensors; the decode's
    own host pool (asked only for a default budget) keeps the stand-in."""
    if isinstance(host_pool.transfer, _BytePool):
        return _real_stage_pool_layout(host_pool, **kwargs)
    return _layout(host_pool, **kwargs)


class TestAgentxPagesAndWindowedDraft(CustomTestCase):
    """The Muse Spark AgentX pairing: 256-token pages of fp8 SEQ_ALONG_LANE
    KV, a 2048-token window, and a windowed DFLASH draft. Such a draft keeps
    its KV in the target's SWA slots, so its host copy is the ``draft_swa``
    sidecar, addressed by the window's host pages, and only the last stage
    (which hosts the draft) has one; no stage has a ``draft`` sidecar."""

    PAGE, WINDOW_PAGES, BRANCH_PAGES = 256, 8, 12
    # A pipeline stage at attention TP 1 holds all 16 KV heads of its layers.
    TARGET_PAGE = (32, 16, 4, 256)
    DRAFT_PAGE = (8, 16, 4, 256)

    # CacheInitParams of the stages' radix caches, beyond the hybrid pools.
    CACHE_PARAMS: dict = {}

    def _pair(self, *, verify=True, store_gb=1.0):
        page, window = self.PAGE, self.WINDOW_PAGES * self.PAGE
        _BytePool.by_address = {}
        caches, self.built = [], []

        def make_cache():
            stage = len(caches)
            cache, allocator = hybrid_cache(
                window=window,
                page=page,
                host_capacity=64 * page,
                swa_capacity=32 * page,
                **self.CACHE_PARAMS,
            )
            host = radix_host_ops.anchor_host_pool(cache)
            swa = radix_host_ops.swa_host_pool(cache)
            host.transfer = _BytePool(f"s{stage}.full", _fp8_sal_pages(16, 3, page))
            swa.transfer = _BytePool(f"s{stage}.swa", _fp8_sal_pages(16, 5, page))
            caches.append(cache)
            return cache, allocator

        draft_window = SimpleNamespace(
            transfer=_BytePool("s1.draft_swa", _fp8_sal_pages(4, 2, page))
        )

        def sidecars(cache):
            last = len(caches) == STAGES and cache is caches[-1]
            return (None, draft_window) if last else (None, None)

        def build_pool(layout, pages, device):
            pool = _BytePool(f"decode.{layout.stage}.{len(self.built)}")
            self.built.append((layout, pages, pool))
            return pool

        overrides = [tpu_envs.SGLANG_PD_OFFLOAD_STAGE_STORE_GB.override(store_gb)]
        if verify:
            overrides.append(tpu_envs.SGLANG_PD_OFFLOAD_VERIFY_PAGES.override(True))
        for override in overrides:
            override.__enter__()
            self.addCleanup(override.__exit__, None, None, None)
        pair = _Pair(
            self,
            make_cache,
            page_size=page,
            sidecars=sidecars,
            layout=_layout_of_real_tensors,
            build_pool=build_pool,
        )
        self.assertEqual(
            [(s.draft, s.draft_swa) for s in pair.stages],
            [(None, None), (None, draft_window)],
        )
        return pair

    def _push(self, pair):
        """Every stage holds the branch and its window in host RAM and pushes
        it; returns the branch's tokens."""
        page = self.PAGE
        session = list(range(self.BRANCH_PAGES * page))
        for stage in pair.stages:
            radix_host_ops.insert_host_prefix(
                stage.cache,
                RadixKey(array("q", session)),
                stage.host.alloc(len(session)),
                page,
                swa_indices=stage.swa_host.alloc(self.WINDOW_PAGES * page),
            )
            stage.scheduler.waiting_queue.append("serving")
        pair.request(1, session)
        pair.decode_asks_for(1)
        pair.ring_step(2 * LAG + 4, ready={"rid-1"})
        pair.decode_step()
        return session

    def _store(self, pair):
        session = self._push(pair)
        pair.decode_transfers("received")
        pair.stage_transfers("sent")
        pair.decode_step()
        pair.ring_step(LAG + 2)
        for stage in pair.stages:
            self.assertEqual(stage.extension.workers.push.stats["stored"], 1)
            stage.cache.evict_host(len(session), FULL)
            self.assertEqual((stage.host.used, stage.swa_host.used), (0, 0))
            # Whatever lands in these pages next must have been read back.
            for pool in (stage.host, stage.swa_host, stage.draft_swa):
                if pool is not None:
                    pool.transfer.reuse_pages()
        return session

    def _recall(self, pair, session):
        tokens = session + list(range(5000, 5000 + self.PAGE))
        pair.request(7, tokens)
        pair.decode.extension.source.offer_stage_prefix(
            room=7, tokens=tokens[: len(session)], scope=(None, None)
        )
        pair.decode_asks_for(7)
        pair.ring_step(2 * LAG + 4, ready={"rid-7"})

    def test_the_decode_keeps_each_stage_in_its_own_256_token_fp8_layout(self):
        pair = self._pair()
        self._push(pair)
        landing = pair.decode.extension.landing
        # Per stage a full pool and a window pool; the last stage's draft
        # window too. No stage has a draft pool that follows the full pages.
        self.assertEqual(
            sorted(landing._pools._pools),
            [
                (0, False, False),
                (0, True, False),
                (1, False, False),
                (1, True, False),
                (1, True, True),
            ],
        )
        full = ("float8_e4m3fn", self.TARGET_PAGE)
        draft = ("float8_e4m3fn", self.DRAFT_PAGE)
        page_bytes = 32 * 16 * 4 * 256
        layouts = {
            (layout.stage, layout.window, layout.tensors[0][1]): (layout, pages)
            for layout, pages, _ in self.built
        }
        self.assertEqual(len(layouts), 5)
        pages, windows = landing._pools.sizes
        for stage in range(STAGES):
            layout, count = layouts[(stage, False, self.TARGET_PAGE)]
            self.assertEqual((layout.tensors, layout.page_bytes), ((full,) * 3, 3 * page_bytes))
            self.assertEqual(count, pages)
            layout, count = layouts[(stage, True, self.TARGET_PAGE)]
            self.assertEqual((layout.tensors, layout.page_bytes), ((full,) * 5, 5 * page_bytes))
            self.assertEqual(count, windows * self.WINDOW_PAGES)
        layout, count = layouts[(1, True, self.DRAFT_PAGE)]
        self.assertEqual((layout.tensors, layout.page_bytes), ((draft,) * 2, 2 * page_bytes // 4))
        # A sidecar has the pages of the pool it follows.
        self.assertEqual(count, windows * self.WINDOW_PAGES)
        # The budget buys whole branches, and the last stage's rank pays for
        # the draft window with its own.
        branch_bytes = self.WINDOW_PAGES * (
            2 * (5 * page_bytes) + 2 * page_bytes // 4
        ) + 4 * self.WINDOW_PAGES * 2 * (3 * page_bytes)
        self.assertEqual(windows, landing._pools._budget_bytes // branch_bytes)
        self.assertEqual(pages, windows * 4 * self.WINDOW_PAGES)

    def test_the_store_can_be_sized_for_branches_of_many_windows(self):
        """By default a stored branch is taken to be four windows long, which
        gives the window pools a fifth of the budget; agentic branches are
        hundreds of windows long."""
        with tpu_envs.SGLANG_PD_OFFLOAD_STAGE_PAGES_PER_WINDOW_PAGE.override(64):
            pair = self._pair(store_gb=8.0)
            self._push(pair)
        pages, windows = pair.decode.extension.landing._pools.sizes
        self.assertEqual(pages, windows * 64 * self.WINDOW_PAGES)
        page_bytes = 32 * 16 * 4 * 256
        window_bytes = self.WINDOW_PAGES * (2 * (5 * page_bytes) + 2 * page_bytes // 4)
        branch_bytes = window_bytes + 64 * self.WINDOW_PAGES * 2 * (3 * page_bytes)
        self.assertEqual(windows, 8 * 2**30 // branch_bytes)
        self.assertGreater(windows, 0)
        self.assertLess(window_bytes / branch_bytes, 0.03)

    def test_the_real_placeholder_pool_is_built_in_that_layout(self):
        """build_stage_pool hands the transfer manager one page of each tensor
        of the stage, fp8 and SEQ_ALONG_LANE-shaped, and nothing else."""
        host_pool = SimpleNamespace(
            transfer=SimpleNamespace(
                _device_tensors=[[t] for t in _fp8_sal_pages(16, 2, self.PAGE)]
            )
        )
        layout = _real_stage_pool_layout(host_pool, stage=7, stages=8, window=True)
        seen = {}

        def transfer(pool, num_host_pages):
            seen["buffers"], seen["pages"] = pool.page_buffers(), num_host_pages
            return "pool"

        with patch("sglang_tpu.raiden_transfer.RaidenKVTransfer", transfer):
            self.assertEqual(
                stage_pool_builder.build_stage_pool(layout, 4096, device="cpu"), "pool"
            )
        self.assertEqual(seen["pages"], 4096)
        self.assertEqual(
            [(t.dtype, tuple(t.shape)) for t in seen["buffers"]],
            [(torch.float8_e4m3fn, (1, *self.TARGET_PAGE))] * 2,
        )
        # A 256-token page of one layer at 16 KV heads: 2048 bytes a token.
        self.assertEqual(layout.page_bytes, 2 * 2048 * self.PAGE)

    def test_the_draft_window_moves_with_the_window_and_every_page_verifies(self):
        pair = self._pair()
        self._push(pair)
        landing = pair.decode.extension.landing
        last = pair.stages[STAGES - 1]
        registered = last.draft_swa.transfer.registrations
        ((name, draft_window),) = registered.items()
        self.assertTrue(name.endswith(":swa:draft"), name)
        (window,) = last.swa_host.transfer.registrations.values()
        # Same UUID and page ids as the window it belongs to.
        self.assertEqual(draft_window, window)
        self.assertEqual(len(window[1]), self.WINDOW_PAGES)
        (read,) = landing._pools.transfer(1, swa=True, draft=True).reads.values()
        (source,) = landing._pools.transfer(1, swa=True).reads.values()
        self.assertEqual(read["remote_block_ids"], window[1])
        self.assertEqual(read["local_block_ids"], source["local_block_ids"])
        self.assertEqual(pair.stages[0].draft_swa, None)

        session = self._store(pair)
        self.assertEqual(
            (landing.store.used_pages, landing.store.used_windows),
            (self.BRANCH_PAGES, 1),
        )
        self._recall(pair, session)
        self.assertEqual(
            [sorted(s.extension.recall._pulls[7].read_ids) for s in pair.stages],
            [["7#px", "7#pxs"], ["7#px", "7#pxs", "7#pxsd"]],
        )
        landed = last.swa_host.transfer.reads["7#pxs"]
        draft_landed = last.draft_swa.transfer.reads["7#pxsd"]
        # The draft window lands at the host page ids of the window's landing.
        self.assertEqual(draft_landed["local_block_ids"], landed["local_block_ids"])
        self.assertEqual(draft_landed["remote_block_ids"], landed["remote_block_ids"])
        pair.stage_transfers("received")
        pair.decode_transfers("sent")
        pair.ring_step(2 * LAG + 4, ready={"rid-7"})
        for stage in pair.stages:
            self.assertEqual(
                (stage.host.used, stage.swa_host.used),
                (len(session), self.WINDOW_PAGES * self.PAGE),
            )
            self.assertEqual(stage.extension.workers.recall.stats["pulls"], 1)
            self.assertEqual(
                host_hit(stage.cache, session), self.BRANCH_PAGES * self.PAGE
            )
        self.assertIn((1, ["rid-7"]), pair.popped)
        # Full pages and window on every stage, the draft window on the last.
        moved = self.BRANCH_PAGES + self.WINDOW_PAGES
        self.assertEqual(
            [s.extension.recall._byte_check.stats for s in pair.stages],
            [
                dict(verified_pages=moved, mismatched_pages=0, unknown_pages=0),
                dict(
                    verified_pages=moved + self.WINDOW_PAGES,
                    mismatched_pages=0,
                    unknown_pages=0,
                ),
            ],
        )

    def test_the_byte_check_sees_a_draft_window_that_did_not_come_back(self):
        pair = self._pair()
        session = self._store(pair)
        self._recall(pair, session)
        pair.stage_transfers("received")
        pair.decode_transfers("sent")
        # The draft window's landing pages hold something else after the read.
        pair.stages[STAGES - 1].draft_swa.transfer.reuse_pages()
        pair.ring_step(2 * LAG + 4, ready={"rid-7"})
        stats = pair.stages[STAGES - 1].extension.recall._byte_check.stats
        self.assertEqual(stats["mismatched_pages"], self.WINDOW_PAGES)
        self.assertEqual(stats["verified_pages"], self.BRANCH_PAGES + self.WINDOW_PAGES)

    def test_no_stage_resumes_when_the_decode_has_no_draft_window_to_return(self):
        """A branch whose draft window the decode cannot serve is not recalled
        by any stage: a prefix must not resume without its draft KV."""
        pair = self._pair(verify=False)
        session = self._store(pair)
        pools = pair.decode.extension.landing._pools
        del pools._pools[(1, True, True)]
        self._recall(pair, session)
        pair.stage_transfers("received")
        pair.decode_transfers("sent")
        pair.ring_step(2 * LAG + 4, ready={"rid-7"})
        for stage in pair.stages:
            self.assertEqual(host_hit(stage.cache, session), 0)
            self.assertEqual((stage.host.used, stage.swa_host.used), (0, 0))
            self.assertEqual(stage.extension.workers.recall.stats["pulls"], 0)
        # The prefill computes the prompt.
        self.assertIn((0, ["rid-7"]), pair.popped)
        self.assertIn((1, ["rid-7"]), pair.popped)


class TestAgentxPagesWithSessionRadixCaches(TestAgentxPagesAndWindowedDraft):
    """The same pairing over radix caches built as the recipe builds them:
    session coverage on (its partitioned eviction orders), session leaves at
    the prompt end. No request here carries a session id, so what a session
    protects is not exercised, only that pushes, host inserts of a recall and
    host eviction run on such a tree."""

    CACHE_PARAMS = dict(enable_session_radix_cache=True, session_leaf_at_prompt_end=True)

    def test_the_stage_trees_are_session_trees(self):
        pair = self._pair()
        for stage in pair.stages:
            self.assertTrue(stage.cache.tree_core.enable_session_radix_cache)
            self.assertTrue(stage.cache.session_leaf_at_prompt_end)


class TestPageByteCheck(CustomTestCase):
    """SGLANG_PD_OFFLOAD_VERIFY_PAGES: a recalled page must hold bytes the
    stage pushed for the same tokens."""

    @staticmethod
    def _pool(blocks, layers=2):
        """A host pool whose manager hands out block bytes."""
        manager = SimpleNamespace(
            read_block_bytes=lambda layer, page: blocks[page] + bytes([layer])
        )
        return SimpleNamespace(transfer=SimpleNamespace(_mgr=manager, layer_num=layers))

    def test_pushed_bytes_verify_and_other_bytes_do_not(self):
        from sglang_tpu.disaggregation.decode_dram_offload.stage_prefill_ops import (
            PageByteCheck,
        )

        check = PageByteCheck(page_size=2)
        tokens = [1, 2, 3, 4, 5, 6]
        source = self._pool({10: b"a", 11: b"b", 12: b"c", 20: b"w"})
        check.record("s", tokens, source, [10, 11, 12], "full")
        check.record("s", tokens, source, [20], "window")
        # The same bytes land in other pages of the pool after a recall.
        landed = self._pool({0: b"a", 1: b"b", 2: b"c", 7: b"w"})
        self.assertEqual(check.verify("s", tokens, landed, [0, 1, 2], "full"), 0)
        self.assertEqual(check.verify("s", tokens, landed, [7], "window"), 0)
        # A shorter recall of the same branch: its first two pages.
        self.assertEqual(check.verify("s", tokens[:4], landed, [0, 1], "full"), 0)
        self.assertEqual(check.stats["verified_pages"], 6)
        # Pages in the wrong order, and a window read as full pages.
        self.assertEqual(check.verify("s", tokens, landed, [1, 0, 2], "full"), 2)
        self.assertEqual(check.verify("s", tokens, landed, [7], "full"), 1)
        self.assertEqual(check.stats["mismatched_pages"], 3)
        # Tokens this stage never pushed are unknown, not wrong.
        self.assertEqual(check.verify("s", [9, 9], landed, [0], "full"), 0)
        self.assertEqual(check.verify("other", tokens, landed, [0, 1, 2], "full"), 0)
        self.assertEqual(check.stats["unknown_pages"], 4)

    def test_the_same_prefix_pushed_twice_keeps_both_contents(self):
        """The decode keeps the first bytes it stored for a page; a later push
        of the same tokens computed in other chunks has other bytes."""
        from sglang_tpu.disaggregation.decode_dram_offload.stage_prefill_ops import (
            PageByteCheck,
        )

        check = PageByteCheck(page_size=2)
        check.record("s", [1, 2], self._pool({0: b"first"}), [0], "full")
        check.record("s", [1, 2], self._pool({0: b"second"}), [0], "full")
        for content in (b"first", b"second"):
            self.assertEqual(
                check.verify("s", [1, 2], self._pool({5: content}), [5], "full"), 0
            )
        self.assertEqual(
            check.verify("s", [1, 2], self._pool({5: b"third"}), [5], "full"), 1
        )

    def test_a_pool_without_block_access_is_skipped(self):
        from sglang_tpu.disaggregation.decode_dram_offload.stage_prefill_ops import (
            PageByteCheck,
        )

        check = PageByteCheck(page_size=2)
        pool = SimpleNamespace(transfer=FakeHostTransfer())
        check.record("s", [1, 2], pool, [0], "full")
        self.assertEqual(check.verify("s", [1, 2], pool, [0], "full"), 0)
        self.assertEqual(sum(check.stats.values()), 0)


if __name__ == "__main__":
    unittest.main()
