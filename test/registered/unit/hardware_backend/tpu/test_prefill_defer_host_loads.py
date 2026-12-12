"""Unit tests for the P/D prefill host-load deferral
(sglang_tpu/prefill_defer_host_loads.py; on for a write_back P/D prefill, no switch).

A real ``UnifiedRadixCache`` on CPU with the write_back copy-ahead window and a fake
raiden controller whose D2H futures complete only when the test says so (the harness
of test_hicache_write_back_copy_ahead.py), a real ``PrefillBudget``, and for the
admission hook a real ``PrefillAdder`` and ``Req``. Covers: a load that must make
room is passed over and its room is made with no blocking wait and nothing leaving
the device before the reduced ack; a load whose room is free is not touched; the
bound on batches; the retry of a pass that admitted nothing; queue order of the room;
the counters; that nothing exists unless the engine is a write_back P/D prefill
(TestAttach); and the unified pool's
read-only room test against what its ``prepare_load_back`` then does.

What a passed-over request waits for (TestDeferredHostPrefix and below): its matched
host prefix is host-locked and survives host pressure; the pin is released when the
request is admitted, leaves the queue, or the cache is reset, and dropped when the
host tier is stuck; the room's copies take free host room only, and a request whose
room the host tier cannot take that way is not passed over; no new room is asked
for behind an earlier demand's copies; a chunked prefill does not start ahead of a
passed-over host load.

Extend deferral (TestExtendDeferral and below): a request
without a host load whose new tokens would make the batch evict is passed over while
the batch so far fits; its room is freed from acknowledged victims only and copied
for without a wait; a pass that admits nothing issues no copy and retries at once; a
batch that evicts anyway takes the request; a chunked prefill does not start ahead
of a passed-over request; the next chunks' room is copied ahead and nothing is
freed for it; the bound; the counters; the admission hook; the unified pool's
``extend_room`` against what ``evict_to_free_tokens`` then does.

Early host loads (TestEarlyHostLoad and below, with the
controller's real ``load`` / ``load_detached`` over an engine whose host-to-device
copies land when the test says so): the copy of a passed-over request is issued
once its room is free, into free pages no tree node names; the request is not
admitted, and its prefix stays host-only for every match, until the pass that
finds the copy acknowledged; a second request that loads the same prefix
meanwhile keeps its own pages and the early ones go back; the pages are released,
after the ack, when the request leaves the queue or is admitted by another path,
and at a cache reset once the copy was waited for; at the bound, in a pass that
passes nobody over and in the retry of a pass that admitted nothing the copy is
waited for and the request admitted; the counters; the unified pool's
``load_targets_free`` with held and staged pages and a draft sidecar.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import unittest
from array import array
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.cache_controller import HiCacheAck
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.managers.schedule_policy import AddReqResult, PrefillAdder
from sglang.srt.mem_cache.allocator import TokenToKVPoolAllocator, swa
from sglang.srt.mem_cache.base_prefix_cache import (
    EvictParams,
    EvictResult,
    InsertParams,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, ReqToTokenPool
from sglang.srt.mem_cache.prefill_budget import PrefillBudget
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.components import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.test_utils import CustomTestCase
from sglang.test.tree_slots import tree_slots_of
from sglang_tpu import hicache_write_back_copy_ahead as copy_ahead_module
from sglang_tpu import prefill_defer_host_loads as defer_module
from sglang_tpu.allocator_tpu import TpuPagedTokenToKVPoolAllocator
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.hicache_write_back_copy_ahead import WriteBackCopyAhead
from sglang_tpu.prefill_defer_host_loads import (
    HostLoadDeferral,
    attach_host_load_deferral,
    deferral_unsupported_reason,
)
from sglang_tpu.raiden_transfer import NOOP_EVENT
from sglang_tpu.tpu_dma_hybrid_cache_controller import (
    TpuDMAHybridCacheController,
)
from sglang_tpu.unified_kv_pool import (
    AttnLayerSpec,
    TpuUnifiedSWAKVPool,
    TpuUnifiedSWATokenToKVPoolAllocator,
    _DraftSwaSidecar,
)

FULL = ComponentType.FULL
KV_SIZE = 64


class _FakeFuture:
    """A raiden D2H future: ready when the test says, and a blocking wait is counted."""

    def __init__(self, waits: list):
        self.ready = False
        self._waits = waits

    def query(self) -> bool:
        return self.ready

    def synchronize(self) -> None:
        if not self.ready:
            self._waits.append(self)
            self.ready = True


class _FakeFence:
    """The KV free fence surface a tree free and free-ahead touch."""

    def __init__(self):
        self.writes_running = True

    def no_running_forward_writes(self, write_horizon) -> bool:
        return not self.writes_running

    @contextmanager
    def freeing_values_written_before(self, write_horizon):
        yield

    @contextmanager
    def forward_write_target(self):
        yield


class _FakeHostPool:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.used = 0

    def available_size(self) -> int:
        return self.capacity - self.used

    def alloc(self, num_tokens: int):
        if num_tokens > self.available_size():
            return None
        indices = torch.arange(self.used, self.used + num_tokens, dtype=torch.int64)
        self.used += num_tokens
        return indices

    def free(self, indices) -> None:
        self.used -= len(indices)

    def clear(self) -> None:
        self.used = 0


class _FakeRaidenController(TpuDMAHybridCacheController):
    """The controller surface the cache's backup and ack paths touch."""

    def __init__(self, *, host_capacity: int):
        self.write_policy = "write_back"
        self.host = _FakeHostPool(host_capacity)
        self.mem_pool_host = SimpleNamespace(
            anchor_entry=SimpleNamespace(
                host_pool=SimpleNamespace(shared_allocation_domain=None),
                host_evict_fn=None,
            ),
            available_size=self.host.available_size,
            clear=self.host.clear,
        )
        self.write_queue: list = []
        self.ack_write_queue: list = []
        self.ack_load_queue: list = []
        self.extra_host_mem_release_queues: dict = {}
        self.waits: list = []

    def write(
        self, device_indices, priority=None, node_id=-1, extra_pools=None, flush=True
    ):
        host_indices = self.host.alloc(len(device_indices))
        if host_indices is None:
            return None
        self.write_queue.append((host_indices, device_indices, node_id))
        if flush:
            self.start_writing()
        return host_indices

    def start_writing(self) -> None:
        if not self.write_queue:
            return
        node_ids = [node_id for _, _, node_id in self.write_queue]
        num_tokens = sum(len(d) for _, d, _ in self.write_queue)
        self.write_queue.clear()
        self.ack_write_queue.append(
            HiCacheAck(
                start_event=NOOP_EVENT,
                finish_event=_FakeFuture(self.waits),
                node_ids=node_ids,
                num_tokens=num_tokens,
            )
        )

    def land_all(self) -> None:
        for ack in self.ack_write_queue:
            ack.finish_event.ready = True

    def reset(self) -> None:
        self.write_queue.clear()
        self.ack_write_queue.clear()


def _build_cache() -> tuple[UnifiedRadixCache, TokenToKVPoolAllocator]:
    set_global_server_args_for_scheduler(ServerArgs(model_path="dummy", page_size=1))
    req_to_token_pool = ReqToTokenPool(
        size=8, max_context_len=128, device="cpu", enable_memory_saver=False
    )
    kv_pool = MHATokenToKVPool(
        size=KV_SIZE,
        page_size=1,
        dtype=torch.bfloat16,
        head_num=2,
        head_dim=64,
        layer_num=2,
        device="cpu",
        enable_memory_saver=False,
    )
    allocator = TokenToKVPoolAllocator(
        size=KV_SIZE,
        dtype=torch.bfloat16,
        device="cpu",
        kvcache=kv_pool,
        need_sort=False,
    )
    params = CacheInitParams(
        disable=False,
        req_to_token_pool=req_to_token_pool,
        token_to_kv_pool_allocator=allocator,
        page_size=1,
        tree_slots=tree_slots_of((FULL,)),
        tree_core_backend="python",
    )
    return UnifiedRadixCache(params), allocator


def _attach_write_back(
    cache: UnifiedRadixCache, *, copy_ahead_tokens: int = 16
) -> _FakeRaidenController:
    controller = _FakeRaidenController(host_capacity=KV_SIZE)
    cache.cache_controller = controller
    # Host frees reach the fake pool, so host eviction makes room again.
    cache.components[FULL]._full_kv_pool_host = controller.host
    cache.host_pool_group = SimpleNamespace(
        free=lambda indices, pool=None: controller.host.free(indices),
        get_pool=lambda pool: controller.host if pool == PoolName.KV else None,
    )
    cache.tree_core.set_hicache_enabled()
    cache.tree_core.is_write_back = True
    cache.is_write_back = True
    cache._write_back_copy_ahead = WriteBackCopyAhead(
        cache=cache, copy_ahead_tokens=copy_ahead_tokens
    )
    return controller


def _insert(cache: UnifiedRadixCache, allocator, tokens: list[int]) -> int:
    value = allocator.alloc(len(tokens))
    assert value is not None
    cache.insert(InsertParams(key=RadixKey(array("q", tokens)), value=value))
    match = cache.match_prefix(MatchPrefixParams(key=RadixKey(array("q", tokens))))
    return match.last_device_node


def _node(cache: UnifiedRadixCache, node_id: int):
    return cache.tree_core.node_by_id(node_id)


def _install_copy_ahead(test: CustomTestCase) -> None:
    """The copy-ahead hooks on ``UnifiedRadixCache`` for one test."""
    names = (
        "init_hicache",
        "_evict",
        "check_hicache_events",
        "_finish_write_through_ack",
        "writing_check",
        "backup_node_for_write_back",
    )
    originals = {name: getattr(UnifiedRadixCache, name) for name in names}
    had_attr = "_write_back_copy_ahead" in vars(UnifiedRadixCache)
    had_poll = "poll_free_ahead_while_waiting" in vars(UnifiedRadixCache)

    def restore():
        for name, value in originals.items():
            setattr(UnifiedRadixCache, name, value)
        if not had_attr:
            del UnifiedRadixCache._write_back_copy_ahead
        if not had_poll:
            del UnifiedRadixCache.poll_free_ahead_while_waiting

    test.addCleanup(restore)
    copy_ahead_module.install(cache_cls=UnifiedRadixCache)


def _stub_adder(cache, allocator, *, can_run_list=None):
    """What ``should_defer_load`` reads of a ``PrefillAdder``, over a real budget."""
    return SimpleNamespace(
        memory_budget=PrefillBudget(allocator, cache),
        page_size=1,
        kv_shard_scratch_spec=None,
        prefill_delayer_single_pass=None,
        can_run_list=[] if can_run_list is None else can_run_list,
    )


def _req(rid: str):
    return SimpleNamespace(rid=rid)


# The budget the adder hands prepare_load_back; the pools-of-their-own path reads
# only the load's own tokens.
_BUDGET = dict(
    state_slots=0,
    request_rows=0,
    full_tokens=0,
    extend_input_len=4,
    max_new_tokens=1,
    window_host_hit_lengths={},
    chunk_limit=None,
)


class TestHostLoadDeferral(CustomTestCase):
    """A queued request whose host load must make room is passed over, and the room
    is made by the copy-ahead window and the free-ahead walk without a wait."""

    def setUp(self):
        _install_copy_ahead(self)

    def _full_device(self, *, free: int = 4, max_batches: int = 4):
        """Seven device-only leaves of 8 tokens and one that leaves ``free`` tokens
        free; no copy is issued yet."""
        cache, allocator = _build_cache()
        controller = _attach_write_back(cache)
        nodes = [_insert(cache, allocator, [i + 1] * 8) for i in range(7)]
        if free < 8:
            nodes.append(_insert(cache, allocator, [9] * (8 - free)))
        self.assertEqual(allocator.available_size(), free)
        deferral = HostLoadDeferral(
            cache=cache,
            copy_ahead=cache._write_back_copy_ahead,
            max_batches=max_batches,
        )
        return cache, allocator, controller, nodes, deferral

    @staticmethod
    def _evicted(cache, nodes) -> list:
        return [n for n in nodes if _node(cache, n).evicted]

    def _defer(self, deferral, adder, req, *, tokens: int = 8) -> bool:
        return deferral.should_defer_load(
            adder, req, load_budget=dict(_BUDGET), host_load_tokens=tokens
        )

    def test_a_load_with_room_free_is_not_passed_over_and_nothing_moves(self):
        cache, allocator, controller, nodes, deferral = self._full_device(free=8)
        adder = _stub_adder(cache, allocator)
        deferral.begin_pass()

        self.assertFalse(self._defer(deferral, adder, _req("x")))

        self.assertEqual(cache._write_back_copy_ahead.room_demand_tokens, 0)
        self.assertEqual(cache._write_back_copy_ahead.pending_node_ids, set())
        self.assertEqual(controller.ack_write_queue, [])
        self.assertEqual(self._evicted(cache, nodes), [])
        self.assertEqual(deferral.num_pending, 0)
        self.assertEqual(deferral.stats.ready, 1)

    def test_room_is_made_without_a_wait_and_only_after_the_reduced_ack(self):
        cache, allocator, controller, nodes, deferral = self._full_device(free=4)
        copy_ahead = cache._write_back_copy_ahead
        adder = _stub_adder(cache, allocator)
        x = _req("x")

        # Pass 1: 8 tokens to load, 4 free, the next victims have no host copy.
        deferral.begin_pass()
        self.assertTrue(self._defer(deferral, adder, x))
        self.assertTrue(deferral.take_deferred(x))
        self.assertFalse(deferral.take_deferred(x))
        deferral.end_pass([], [x])

        # Its room is asked for and the victims' copies are issued, unwaited; no
        # page left the device.
        self.assertEqual(copy_ahead.room_demand_tokens, 8)
        self.assertEqual(copy_ahead.pending_node_ids, set(nodes[:2]))
        self.assertEqual(len(controller.ack_write_queue), 1)
        self.assertEqual(controller.waits, [])
        self.assertEqual(self._evicted(cache, nodes), [])
        self.assertEqual(allocator.available_size(), 4)

        # The copies land on this rank; without the poll's reduced count nothing
        # may leave (the walk itself reaps nothing).
        controller.land_all()
        self.assertEqual(copy_ahead.free_ahead(), 0)
        self.assertEqual(self._evicted(cache, nodes), [])

        # The next step's HiCache poll reaps the acks and demotes for the room, in
        # eviction order and no further than the room.
        cache.check_hicache_events()
        self.assertEqual(self._evicted(cache, nodes), nodes[:1])
        self.assertEqual(allocator.available_size(), 12)
        for node_id in nodes[:1]:
            self.assertTrue(cache.tree_core.is_backuped(node_id))

        # Pass 2: the room is free, the request takes the unmodified path.
        deferral.begin_pass()
        self.assertEqual(copy_ahead.room_demand_tokens, 0)
        self.assertFalse(self._defer(deferral, adder, x))
        self.assertFalse(deferral.take_deferred(x))
        deferral.end_pass([x], [x])
        self.assertEqual(deferral.num_pending, 0)
        self.assertEqual(controller.waits, [])
        stats = deferral.stats
        self.assertEqual((stats.requests, stats.deferrals, stats.admitted), (1, 1, 1))
        self.assertEqual((stats.admitted_passes, stats.admitted_batches), (1, 0))

    def test_acked_victims_leave_at_once_and_the_request_is_not_passed_over(self):
        cache, allocator, controller, nodes, deferral = self._full_device(free=4)
        # The window's copies were made and acknowledged in earlier steps.
        cache.check_hicache_events()
        controller.land_all()
        cache.check_hicache_events()
        self.assertEqual(self._evicted(cache, nodes), [])
        adder = _stub_adder(cache, allocator)

        deferral.begin_pass()
        self.assertFalse(self._defer(deferral, adder, _req("x")))

        self.assertEqual(self._evicted(cache, nodes), nodes[:1])
        self.assertEqual(deferral.stats.made_ready, 1)
        self.assertEqual(deferral.num_pending, 0)
        self.assertEqual(controller.waits, [])

    def test_a_locked_victim_and_one_the_fence_would_hold_stay(self):
        cache, allocator, controller, nodes, deferral = self._full_device(free=4)
        cache.check_hicache_events()
        controller.land_all()
        cache.check_hicache_events()
        adder = _stub_adder(cache, allocator)

        # A running or queued request locks the first victim: the walk takes the
        # next one, never the locked node.
        lock = cache.inc_lock_ref(nodes[0]).to_dec_params()
        deferral.begin_pass()
        self.assertFalse(self._defer(deferral, adder, _req("x")))
        self.assertEqual(self._evicted(cache, nodes), nodes[1:2])
        cache.dec_lock_ref(nodes[0], lock)

        # A victim a running forward may still write stays, and the request waits.
        allocator.alloc(8)
        allocator.kv_free_fence = _FakeFence()
        deferral.begin_pass()
        self.assertTrue(self._defer(deferral, adder, _req("y")))
        self.assertEqual(self._evicted(cache, nodes), nodes[1:2])
        self.assertEqual(controller.waits, [])

    def test_a_request_is_passed_over_while_at_most_max_batches_are_launched(self):
        cache, allocator, controller, nodes, deferral = self._full_device(
            free=4, max_batches=3
        )
        adder = _stub_adder(cache, allocator)
        x, z = _req("x"), _req("z")
        passed_over = []
        # The copies never land: the room is never free. Every pass forms a batch.
        for _ in range(6):
            deferral.begin_pass([x, z])
            passed_over.append(self._defer(deferral, adder, x))
            deferral.take_deferred(x)
            deferral.end_pass([z], [x, z])

        self.assertEqual(passed_over, [True, True, True, False, False, False])
        self.assertEqual(deferral.stats.expired, 1)
        self.assertEqual(deferral.stats.deferrals, 3)
        self.assertEqual(controller.waits, [])
        # Still queued: it stays known, so it is never passed over again.
        self.assertEqual(deferral.num_pending, 1)

    def test_batches_of_passes_that_do_not_reach_the_request_count(self):
        cache, allocator, controller, nodes, deferral = self._full_device(
            free=4, max_batches=3
        )
        adder = _stub_adder(cache, allocator)
        x, z = _req("x"), _req("z")
        deferral.begin_pass([x, z])
        self.assertTrue(self._defer(deferral, adder, x))
        deferral.take_deferred(x)
        deferral.end_pass([z], [x, z])
        # Two passes that end before x's place in the queue (a chunked prefill
        # that spends the pass's budget): each launches a batch, x is not asked.
        for _ in range(2):
            deferral.begin_pass([x, z])
            deferral.end_pass([z], [x, z])

        # Three batches were launched while x was passed over: no more.
        deferral.begin_pass([x, z])
        self.assertFalse(self._defer(deferral, adder, x))
        self.assertEqual(deferral.stats.expired, 1)
        self.assertEqual(deferral.stats.deferrals, 1)
        self.assertEqual(deferral.stats.batches_while_pending, 3)

    def test_a_pass_that_forms_no_batch_is_followed_by_one_that_passes_nobody_over(
        self,
    ):
        cache, allocator, controller, nodes, deferral = self._full_device(free=4)
        adder = _stub_adder(cache, allocator)
        x = _req("x")
        passed_over = []
        # The passes end at a request behind x that is refused, with nothing
        # admitted: no batch, and no retry inside the pass.
        for _ in range(4):
            deferral.begin_pass([x])
            passed_over.append(self._defer(deferral, adder, x))
            deferral.take_deferred(x)
            deferral.end_pass([], [x])

        # No batch ran ahead of x, so the bound is not used up; every other pass
        # gives x the unmodified path.
        self.assertEqual(passed_over, [True, False, True, False])
        self.assertEqual(deferral.stats.expired, 0)
        self.assertEqual(deferral.stats.batches_while_pending, 0)

    def test_a_pass_that_returns_early_does_not_use_up_the_unmodified_pass(self):
        cache, allocator, controller, nodes, deferral = self._full_device(free=4)
        adder = _stub_adder(cache, allocator)
        x = _req("x")
        deferral.begin_pass([x])
        self.assertTrue(self._defer(deferral, adder, x))
        deferral.end_pass([], [x])
        # A pass that returns before the admission loop (no end_pass).
        deferral.begin_pass([x])
        deferral.begin_pass([x])
        self.assertFalse(self._defer(deferral, adder, x))

    def test_max_batches_zero_never_passes_over(self):
        cache, allocator, controller, nodes, deferral = self._full_device(
            free=4, max_batches=0
        )
        deferral.begin_pass()
        self.assertFalse(
            self._defer(deferral, _stub_adder(cache, allocator), _req("x"))
        )
        self.assertEqual(cache._write_back_copy_ahead.pending_node_ids, set())

    def test_a_cache_no_longer_write_back_passes_nobody_over(self):
        # The policy changed while the engine runs (a storage backend attached
        # with another one): the unmodified path, and nothing is asked.
        cache, allocator, controller, nodes, deferral = self._full_device(free=4)
        copy_ahead = cache._write_back_copy_ahead
        adder = _stub_adder(cache, allocator)
        cache.is_write_back = False
        deferral.begin_pass()
        self.assertFalse(self._defer(deferral, adder, _req("x")))
        self.assertEqual(copy_ahead.room_demand_tokens, 0)
        self.assertEqual(copy_ahead.pending_node_ids, set())
        self.assertEqual(deferral.num_pending, 0)

        cache.is_write_back = True
        deferral.begin_pass()
        self.assertTrue(self._defer(deferral, adder, _req("x")))

    def test_a_pass_that_admits_nothing_takes_the_passed_over_requests_again(self):
        cache, allocator, controller, nodes, deferral = self._full_device(free=4)
        adder = _stub_adder(cache, allocator)
        x, y, z = _req("x"), _req("y"), _req("z")

        # The scheduler's admission loop: z needs no host load and is refused.
        deferral.begin_pass()
        seen = []
        for req in deferral.with_retry([x, y, z], adder):
            seen.append(req.rid)
            if req is z:
                continue
            if self._defer(deferral, adder, req):
                self.assertTrue(deferral.take_deferred(req))
                continue
            # The unmodified path (which may wait) admits it.
            adder.can_run_list.append(req)
        deferral.end_pass(adder.can_run_list, [x, y, z])

        # Nothing else could run, so x and y were taken again, in queue order,
        # and not passed over the second time.
        self.assertEqual(seen, ["x", "y", "z", "x", "y"])
        self.assertEqual(adder.can_run_list, [x, y])
        self.assertEqual(deferral.stats.retried, 1)
        self.assertEqual(deferral.num_pending, 0)

    def test_a_pass_that_admits_another_request_does_not_retry(self):
        cache, allocator, controller, nodes, deferral = self._full_device(free=4)
        adder = _stub_adder(cache, allocator)
        x, z = _req("x"), _req("z")

        deferral.begin_pass()
        seen = []
        for req in deferral.with_retry([x, z], adder):
            seen.append(req.rid)
            if req is x and self._defer(deferral, adder, req):
                self.assertTrue(deferral.take_deferred(req))
                continue
            adder.can_run_list.append(req)
        deferral.end_pass(adder.can_run_list, [x, z])

        # z ran in the batch x would have held; x stays queued, known and counted.
        self.assertEqual(seen, ["x", "z"])
        self.assertEqual(adder.can_run_list, [z])
        self.assertEqual(deferral.stats.retried, 0)
        self.assertEqual(deferral.num_pending, 1)
        self.assertEqual(deferral.stats.batches_while_pending, 1)

    def test_only_the_oldest_passed_over_request_asks_for_room(self):
        cache, allocator, controller, nodes, deferral = self._full_device(free=4)
        copy_ahead = cache._write_back_copy_ahead
        adder = _stub_adder(cache, allocator)

        deferral.begin_pass()
        self.assertTrue(self._defer(deferral, adder, _req("x"), tokens=8))
        with patch.object(copy_ahead, "refill", wraps=copy_ahead.refill) as refill:
            self.assertTrue(self._defer(deferral, adder, _req("y"), tokens=24))
            refill.assert_not_called()

        # The room is x's; y's larger need does not widen it while x waits.
        self.assertEqual(copy_ahead.room_demand_tokens, 8)

    def test_the_room_is_dropped_when_the_request_is_not_passed_over_again(self):
        cache, allocator, controller, nodes, deferral = self._full_device(free=4)
        copy_ahead = cache._write_back_copy_ahead
        adder = _stub_adder(cache, allocator)
        x = _req("x")
        deferral.begin_pass()
        self.assertTrue(self._defer(deferral, adder, x))
        deferral.end_pass([], [x])
        self.assertEqual(copy_ahead.room_demand_tokens, 8)

        # x was aborted: the next pass does not reach it.
        deferral.begin_pass()
        deferral.end_pass([], [])

        self.assertEqual(copy_ahead.room_demand_tokens, 0)
        self.assertEqual(deferral.num_pending, 0)
        self.assertEqual(deferral.stats.left_queue, 1)
        # With no demand and no reserve the poll demotes nothing.
        controller.land_all()
        cache.check_hicache_events()
        self.assertEqual(self._evicted(cache, nodes), [])

    def test_batches_formed_while_a_request_waits_are_counted(self):
        cache, allocator, controller, nodes, deferral = self._full_device(free=4)
        adder = _stub_adder(cache, allocator)
        x, z = _req("x"), _req("z")
        for _ in range(2):
            deferral.begin_pass()
            self.assertTrue(self._defer(deferral, adder, x))
            deferral.take_deferred(x)
            deferral.end_pass([z], [x, z])
        # A pass that forms no batch counts toward the bound, not as a batch.
        deferral.begin_pass()
        self.assertTrue(self._defer(deferral, adder, x))
        deferral.end_pass([], [x])
        controller.land_all()
        cache.check_hicache_events()
        deferral.begin_pass()
        self.assertFalse(self._defer(deferral, adder, x))
        deferral.end_pass([x], [x])

        stats = deferral.stats
        self.assertEqual(stats.batches, 3)
        self.assertEqual(stats.batches_while_pending, 2)
        self.assertEqual((stats.admitted, stats.admitted_batches), (1, 2))
        self.assertEqual((stats.admitted_passes, stats.max_batches), (3, 2))

    def test_candidates_the_adder_has_already_recorded_are_not_passed_over(self):
        cache, allocator, controller, nodes, deferral = self._full_device(free=4)
        for field in ("kv_shard_scratch_spec", "prefill_delayer_single_pass"):
            adder = _stub_adder(cache, allocator)
            setattr(adder, field, object())
            deferral.begin_pass()
            self.assertFalse(self._defer(deferral, adder, _req(field)))
        self.assertEqual(cache._write_back_copy_ahead.pending_node_ids, set())

    def test_a_budget_that_reclaims_by_its_own_rules_is_left_alone(self):
        cache, allocator, controller, nodes, deferral = self._full_device(free=4)

        class _OwnReclaim(PrefillBudget):
            def prepare_load_back(self, **kwargs) -> bool:
                return True

        adder = _stub_adder(cache, allocator)
        adder.memory_budget = _OwnReclaim(allocator, cache)
        deferral.begin_pass()
        self.assertFalse(self._defer(deferral, adder, _req("x")))
        self.assertEqual(deferral.stats.unsupported, 1)
        self.assertEqual(cache._write_back_copy_ahead.room_demand_tokens, 0)

    def test_the_diag_line_is_printed_on_the_log_rank_only(self):
        cache, allocator, controller, nodes, deferral = self._full_device(free=4)
        adder = _stub_adder(cache, allocator)
        x = _req("x")
        from sglang_tpu import cache_wait_diag

        z = _req("z")
        for on_log_rank in (False, True):
            deferral.begin_pass()
            self._defer(deferral, adder, x)
            deferral.stats.since -= 2 * defer_module._STATS_LOG_INTERVAL_S
            on_rank = patch.object(
                cache_wait_diag, "logs_on_this_rank", return_value=on_log_rank
            )
            with on_rank, patch.object(defer_module.logger, "info") as info:
                deferral.end_pass([z], [x, z])
            self.assertEqual(info.call_count, int(on_log_rank))
            # The window restarts either way.
            self.assertEqual(deferral.stats.deferrals, 0)
        line = info.call_args.args[0] % info.call_args.args[1:]
        self.assertIn("Prefill defer diag over", line)
        self.assertIn("requests deferred 0 in 1 deferrals", line)
        self.assertIn("reached the bound of 4 batches 0", line)
        self.assertIn("host pins taken 0, released 0, held now 0", line)
        self.assertIn("the host tier could not take the room 0", line)
        self.assertIn("lost their prefix while deferred 0", line)
        self.assertIn("pending now 1", line)


def _extend_req(rid: str, *, extend: int, total: int = 0, prefix: int = 0):
    """What the deferral reads of a request admitted for ``extend`` new tokens of a
    prompt of ``total`` (default: the extend finishes it)."""
    total = total or prefix + extend
    return SimpleNamespace(
        rid=rid,
        prefix_len=prefix,
        extend_end=prefix + extend,
        full_untruncated_fill_ids=[0] * total,
    )


class TestExtendDeferral(CustomTestCase):
    """A queued request with no host load whose new tokens would make the batch
    evict is passed over, and its room is made without a wait."""

    def setUp(self):
        _install_copy_ahead(self)

    def _full_device(
        self, *, free: int = 4, max_batches: int = 4, ahead_chunks: int = 0
    ):
        """Seven device-only leaves of 8 tokens and one that leaves ``free`` tokens
        free; no copy is issued yet. Page size 1: an extend of n tokens makes
        room for n + 1."""
        cache, allocator = _build_cache()
        controller = _attach_write_back(cache)
        nodes = [_insert(cache, allocator, [i + 1] * 8) for i in range(7)]
        if free < 8:
            nodes.append(_insert(cache, allocator, [9] * (8 - free)))
        self.assertEqual(allocator.available_size(), free)
        deferral = HostLoadDeferral(
            cache=cache,
            copy_ahead=cache._write_back_copy_ahead,
            max_batches=max_batches,
            defer_extends=True,
            ahead_chunks=ahead_chunks,
        )
        return cache, allocator, controller, nodes, deferral

    @staticmethod
    def _evicted(cache, nodes) -> list:
        return [n for n in nodes if _node(cache, n).evicted]

    @staticmethod
    def _defer(deferral, adder, req, *, extend: int = 7, chunked: bool = False):
        return deferral.should_defer_extend(
            adder, req, extend_len=extend, is_chunked=chunked
        )

    def test_an_extend_that_fits_is_not_passed_over_and_nothing_moves(self):
        cache, allocator, controller, nodes, deferral = self._full_device(free=8)
        copy_ahead = cache._write_back_copy_ahead
        adder = _stub_adder(cache, allocator)
        deferral.begin_pass()

        self.assertFalse(self._defer(deferral, adder, _req("x")))

        self.assertEqual(copy_ahead.extend_room_demand_tokens, 0)
        self.assertEqual(copy_ahead.pending_node_ids, set())
        self.assertEqual(controller.ack_write_queue, [])
        self.assertEqual(self._evicted(cache, nodes), [])
        self.assertEqual(deferral.num_pending, 0)
        self.assertEqual(deferral.stats.extend_ready, 1)

    def test_a_deferral_of_host_loads_only_never_passes_an_extend_over(self):
        cache, allocator, controller, nodes, deferral = self._full_device(free=4)
        deferral.defer_extends = False
        copy_ahead = cache._write_back_copy_ahead
        adder = _stub_adder(cache, allocator)
        deferral.begin_pass()

        with patch.object(
            copy_ahead, "free_ahead", wraps=copy_ahead.free_ahead
        ) as walk:
            self.assertFalse(self._defer(deferral, adder, _req("x")))
            deferral.end_pass([], [])
        walk.assert_not_called()
        self.assertEqual(copy_ahead.extend_room_demand_tokens, 0)
        self.assertEqual(copy_ahead.extend_copy_demand_tokens, 0)
        self.assertEqual(copy_ahead.pending_node_ids, set())
        self.assertEqual(deferral.stats.extend_deferrals, 0)

    def test_room_is_made_without_a_wait_and_only_after_the_reduced_ack(self):
        cache, allocator, controller, nodes, deferral = self._full_device(free=4)
        copy_ahead = cache._write_back_copy_ahead
        x = _req("x")
        # Pass 1: z (2 new tokens, room for 3) fits in the 4 free tokens; x (7 new
        # tokens, room for 8) would make the batch evict.
        z = _extend_req("z", extend=2)
        adder = _stub_adder(cache, allocator)
        deferral.begin_pass()
        self.assertTrue(self._defer(deferral, adder, x))
        self.assertTrue(deferral.take_deferred(x))
        # Nothing was copied or freed on the admission path.
        self.assertEqual(copy_ahead.pending_node_ids, set())
        self.assertEqual(self._evicted(cache, nodes), [])
        self.assertFalse(self._defer(deferral, adder, z, extend=2))
        adder.can_run_list.append(z)
        deferral.end_pass(adder.can_run_list, [x, z])

        # The batch formed without x and evicts nothing: x's room is asked for and
        # its victims' copies are issued, unwaited; no page left the device.
        self.assertEqual(copy_ahead.extend_room_demand_tokens, 8)
        self.assertEqual(copy_ahead.extend_copy_demand_tokens, 0)
        self.assertEqual(copy_ahead.pending_node_ids, set(nodes[:2]))
        self.assertEqual(controller.waits, [])
        self.assertEqual(self._evicted(cache, nodes), [])

        # The batch takes its pages; the copies land on this rank; without the
        # poll's reduced count nothing may leave.
        self.assertIsNotNone(allocator.alloc(3))
        controller.land_all()
        self.assertEqual(copy_ahead.free_ahead(), 0)
        self.assertEqual(self._evicted(cache, nodes), [])

        # The next step's HiCache poll reaps the acks and demotes for the room, in
        # eviction order and no further than the room.
        cache.check_hicache_events()
        self.assertEqual(self._evicted(cache, nodes), nodes[:1])
        self.assertEqual(allocator.available_size(), 9)

        # Pass 2: the room is free, the request takes the unmodified path.
        adder = _stub_adder(cache, allocator)
        deferral.begin_pass()
        self.assertEqual(copy_ahead.extend_room_demand_tokens, 0)
        self.assertFalse(self._defer(deferral, adder, x))
        self.assertFalse(deferral.take_deferred(x))
        x_admitted = _extend_req("x", extend=7)
        deferral.end_pass([x_admitted], [x_admitted])
        self.assertEqual(deferral.num_pending, 0)
        self.assertEqual(controller.waits, [])
        stats = deferral.stats
        self.assertEqual((stats.extend_requests, stats.extend_deferrals), (1, 1))
        self.assertEqual((stats.admitted, stats.extend_admitted), (1, 1))
        # Host-load counters are not touched.
        self.assertEqual((stats.requests, stats.deferrals), (0, 0))

    def test_acked_victims_leave_at_once_and_the_request_is_not_passed_over(self):
        cache, allocator, controller, nodes, deferral = self._full_device(free=4)
        copy_ahead = cache._write_back_copy_ahead
        # The window's copies were made and acknowledged in earlier steps.
        cache.check_hicache_events()
        controller.land_all()
        cache.check_hicache_events()
        self.assertEqual(self._evicted(cache, nodes), [])
        adder = _stub_adder(cache, allocator)

        deferral.begin_pass()
        self.assertFalse(self._defer(deferral, adder, _req("x")))

        # What its own eviction would have demoted first, without a wait.
        self.assertEqual(self._evicted(cache, nodes), nodes[:1])
        self.assertEqual(deferral.stats.extend_made_ready, 1)
        self.assertEqual(deferral.num_pending, 0)
        self.assertEqual(copy_ahead.extend_room_demand_tokens, 0)
        self.assertEqual(controller.waits, [])

    def test_a_pass_that_admits_nothing_retries_at_once_and_issues_no_copy(self):
        cache, allocator, controller, nodes, deferral = self._full_device(free=4)
        copy_ahead = cache._write_back_copy_ahead
        adder = _stub_adder(cache, allocator)
        # The requests as the scheduler holds them: the same objects are queued,
        # passed over and admitted.
        x, y = _extend_req("x", extend=7), _extend_req("y", extend=7)

        deferral.begin_pass()
        seen = []
        for req in deferral.with_retry([x, y], adder):
            seen.append(req.rid)
            if self._defer(deferral, adder, req):
                self.assertTrue(deferral.take_deferred(req))
                continue
            # The unmodified path (whose allocation may evict and wait).
            adder.can_run_list.append(req)
        deferral.end_pass(adder.can_run_list, [x, y])

        # Every queued request would evict: the oldest is taken again at once, in
        # queue order, and y joins the batch that evicts anyway.
        self.assertEqual(seen, ["x", "y", "x", "y"])
        self.assertEqual([r.rid for r in adder.can_run_list], ["x", "y"])
        self.assertEqual(deferral.stats.retried, 1)
        self.assertEqual(deferral.num_pending, 0)
        # No copy was issued for it: its own eviction finds its victims unlocked.
        self.assertEqual(copy_ahead.pending_node_ids, set())
        self.assertEqual(controller.ack_write_queue, [])
        self.assertEqual(copy_ahead.extend_room_demand_tokens, 0)
        self.assertEqual(self._evicted(cache, nodes), [])

    def test_a_batch_that_evicts_anyway_takes_the_request(self):
        cache, allocator, controller, nodes, deferral = self._full_device(free=4)
        copy_ahead = cache._write_back_copy_ahead
        # The batch already holds a request whose 20 new tokens do not fit.
        adder = _stub_adder(
            cache, allocator, can_run_list=[_extend_req("big", extend=20)]
        )
        deferral.begin_pass()

        self.assertFalse(self._defer(deferral, adder, _req("x")))

        self.assertEqual(deferral.stats.extend_joined, 1)
        self.assertEqual(deferral.num_pending, 0)
        self.assertEqual(copy_ahead.extend_room_demand_tokens, 0)
        self.assertEqual(copy_ahead.pending_node_ids, set())

    def test_the_batch_so_far_is_part_of_the_room(self):
        cache, allocator, controller, nodes, deferral = self._full_device(free=8)
        # 3 tokens of room are taken by z; x alone (room for 6) would fit in 8.
        adder = _stub_adder(cache, allocator, can_run_list=[_extend_req("z", extend=2)])
        deferral.begin_pass()
        self.assertTrue(self._defer(deferral, adder, _req("x"), extend=5))
        self.assertEqual(cache._write_back_copy_ahead.extend_room_demand_tokens, 9)

        adder = _stub_adder(cache, allocator)
        deferral.begin_pass()
        self.assertFalse(self._defer(deferral, adder, _req("x"), extend=5))

    def test_a_request_is_passed_over_while_at_most_max_batches_are_launched(self):
        cache, allocator, controller, nodes, deferral = self._full_device(
            free=4, max_batches=3
        )
        x = _req("x")
        z = _extend_req("z", extend=1)
        passed_over = []
        # The copies never land: the room is never free.
        for _ in range(6):
            adder = _stub_adder(cache, allocator)
            deferral.begin_pass()
            passed_over.append(self._defer(deferral, adder, x))
            deferral.take_deferred(x)
            deferral.end_pass([z], [x, z])

        self.assertEqual(passed_over, [True, True, True, False, False, False])
        self.assertEqual(deferral.stats.expired, 1)
        self.assertEqual(deferral.stats.extend_deferrals, 3)
        self.assertEqual(controller.waits, [])
        self.assertEqual(self._evicted(cache, nodes), [])

    def test_only_the_oldest_passed_over_request_asks_for_room(self):
        cache, allocator, controller, nodes, deferral = self._full_device(free=4)
        copy_ahead = cache._write_back_copy_ahead
        adder = _stub_adder(cache, allocator)
        deferral.begin_pass()
        self.assertTrue(self._defer(deferral, adder, _req("x"), extend=7))
        with patch.object(
            copy_ahead, "free_ahead", wraps=copy_ahead.free_ahead
        ) as walk:
            self.assertTrue(self._defer(deferral, adder, _req("y"), extend=23))
            walk.assert_not_called()
        self.assertEqual(copy_ahead.extend_room_demand_tokens, 8)
        deferral.end_pass([], [_req("x"), _req("y")])
        self.assertEqual(copy_ahead.extend_room_demand_tokens, 8)

    def test_a_chunked_prefill_does_not_start_ahead_of_a_passed_over_request(self):
        cache, allocator, controller, nodes, deferral = self._full_device(free=4)
        adder = _stub_adder(cache, allocator)
        deferral.begin_pass()
        # Nothing is passed over yet: a first chunk that fits is admitted.
        self.assertFalse(
            self._defer(deferral, adder, _req("w"), extend=2, chunked=True)
        )
        self.assertTrue(self._defer(deferral, adder, _req("x")))
        # y's first chunk fits, but y would hold the chunk slot ahead of x.
        self.assertTrue(self._defer(deferral, adder, _req("y"), extend=2, chunked=True))
        self.assertEqual(deferral.stats.extend_held_back, 1)
        # A request that fits whole is admitted behind x as before.
        self.assertFalse(self._defer(deferral, adder, _req("z"), extend=2))
        self.assertEqual(deferral.num_pending, 2)

    def test_the_next_chunks_room_is_copied_ahead_and_nothing_is_freed_for_it(self):
        cache, allocator, controller, nodes, deferral = self._full_device(
            free=4, ahead_chunks=4
        )
        copy_ahead = cache._write_back_copy_ahead
        copy_ahead.copy_ahead_tokens = 8
        # The batch is one 4-token chunk (room for 5: it must evict) of a
        # 40-token prompt.
        chunk = _extend_req("c", extend=4, total=40)
        deferral.begin_pass()
        deferral.end_pass([chunk], [])

        # Four more chunks, a page each: 20 tokens. The batch's own eviction comes
        # first, so no copy is issued under it.
        self.assertEqual(copy_ahead.extend_copy_demand_tokens, 20)
        self.assertEqual(copy_ahead.extend_room_demand_tokens, 0)
        self.assertEqual(copy_ahead.pending_node_ids, set())
        self.assertEqual(
            (deferral.stats.ahead_passes, deferral.stats.ahead_tokens), (1, 20)
        )

        # The next poll sizes the window to the 16 tokens still to be freed for
        # them (8 configured) and copies their victims, unwaited.
        cache.check_hicache_events()
        self.assertEqual(copy_ahead.pending_node_ids, set(nodes[:2]))
        self.assertEqual(controller.waits, [])
        # Acknowledged, they stay on device: nothing is freed ahead for a chunk.
        controller.land_all()
        cache.check_hicache_events()
        self.assertEqual(self._evicted(cache, nodes), [])
        self.assertEqual(allocator.available_size(), 4)

        # The chunk's own eviction then demotes them without a wait.
        cache.evict(EvictParams(num_tokens=16))
        self.assertEqual(self._evicted(cache, nodes), nodes[:2])
        self.assertEqual(controller.waits, [])

        # The next pass drops the demand until it asks again.
        deferral.begin_pass()
        self.assertEqual(copy_ahead.extend_copy_demand_tokens, 0)

    def test_chunks_ahead_of_a_batch_that_fits_are_copied_at_the_end_of_the_pass(
        self,
    ):
        cache, allocator, controller, nodes, deferral = self._full_device(
            free=4, ahead_chunks=4
        )
        copy_ahead = cache._write_back_copy_ahead
        copy_ahead.copy_ahead_tokens = 8
        # A 3-token chunk (room for 4) fits in the 4 free tokens.
        chunk = _extend_req("c", extend=3, total=40)
        deferral.begin_pass()
        deferral.end_pass([chunk], [])

        # 16 tokens of chunks ahead and the 4 the batch is about to take, 4 free:
        # 16 to be freed.
        self.assertEqual(copy_ahead.pending_node_ids, set(nodes[:2]))
        self.assertEqual(controller.waits, [])
        self.assertEqual(self._evicted(cache, nodes), [])
        self.assertEqual(copy_ahead.extend_copy_demand_tokens, 16)

    def test_a_prompt_that_ends_in_the_batch_asks_for_nothing(self):
        cache, allocator, controller, nodes, deferral = self._full_device(
            free=4, ahead_chunks=4
        )
        copy_ahead = cache._write_back_copy_ahead
        deferral.begin_pass()
        deferral.end_pass([_extend_req("c", extend=3)], [])
        self.assertEqual(copy_ahead.extend_copy_demand_tokens, 0)
        self.assertEqual(copy_ahead.pending_node_ids, set())
        self.assertEqual(deferral.stats.ahead_passes, 0)

    def test_the_diag_line_counts_extend_deferrals_separately(self):
        cache, allocator, controller, nodes, deferral = self._full_device(free=4)
        adder = _stub_adder(cache, allocator)
        x = _req("x")
        from sglang_tpu import cache_wait_diag

        deferral.begin_pass()
        self._defer(deferral, adder, x)
        deferral.stats.since -= 2 * defer_module._STATS_LOG_INTERVAL_S
        on_rank = patch.object(cache_wait_diag, "logs_on_this_rank", return_value=True)
        with on_rank, patch.object(defer_module.logger, "info") as info:
            deferral.end_pass([], [x])
        line = info.call_args.args[0] % info.call_args.args[1:]
        self.assertIn("requests deferred 0 in 0 deferrals; admitted", line)
        self.assertIn("extends: requests deferred 1 in 1 deferrals", line)
        self.assertIn("pending now 1", line)


class TestExtendRoomOnCopyAhead(CustomTestCase):
    """``extend_room_demand_tokens`` and ``extend_copy_demand_tokens``: 0 leaves the
    window and the free-ahead walk as they were."""

    def setUp(self):
        _install_copy_ahead(self)

    def _cache(self, *, copy_ahead_tokens: int):
        cache, allocator = _build_cache()
        controller = _attach_write_back(cache, copy_ahead_tokens=copy_ahead_tokens)
        nodes = [_insert(cache, allocator, [i + 1] * 8) for i in range(7)]
        return cache, allocator, controller, nodes

    def test_the_extend_room_is_a_window_and_a_free_ahead_target(self):
        cache, allocator, controller, nodes = self._cache(copy_ahead_tokens=8)
        copy_ahead = cache._write_back_copy_ahead
        # 8 free; an extend that needs 32 has 24 still to free: three victims.
        copy_ahead.extend_room_demand_tokens = 32
        self.assertTrue(copy_ahead.wants_free_ahead())
        self.assertEqual(copy_ahead.free_target_tokens(), 0)

        cache.check_hicache_events()
        self.assertEqual(copy_ahead.pending_node_ids, set(nodes[:3]))
        self.assertEqual(controller.waits, [])
        controller.land_all()
        cache.check_hicache_events()
        self.assertEqual([n for n in nodes if _node(cache, n).evicted], nodes[:3])
        self.assertEqual(allocator.available_size(), 32)

    def test_the_copy_demand_is_a_window_only(self):
        cache, allocator, controller, nodes = self._cache(copy_ahead_tokens=8)
        copy_ahead = cache._write_back_copy_ahead
        copy_ahead.extend_copy_demand_tokens = 32
        self.assertFalse(copy_ahead.wants_free_ahead())

        with patch.object(
            copy_ahead, "free_ahead", wraps=copy_ahead.free_ahead
        ) as walk:
            cache.check_hicache_events()
            controller.land_all()
            cache.check_hicache_events()
        walk.assert_not_called()
        for node_id in nodes[:3]:
            self.assertTrue(cache.tree_core.is_backuped(node_id))
        self.assertFalse(cache.tree_core.is_backuped(nodes[3]))
        self.assertEqual([n for n in nodes if _node(cache, n).evicted], [])
        self.assertEqual(controller.waits, [])

    def test_no_demand_leaves_the_shortfall_as_it_was(self):
        cache, allocator, controller, nodes = self._cache(copy_ahead_tokens=8)
        copy_ahead = cache._write_back_copy_ahead
        self.assertFalse(copy_ahead.wants_free_ahead())
        copy_ahead.free_ahead_tokens = 24
        self.assertTrue(copy_ahead.wants_free_ahead())
        # 8 free of a reserve of 24.
        self.assertEqual(copy_ahead._free_ahead_shortfall(), 16)
        copy_ahead.room_demand_tokens = 40
        self.assertEqual(copy_ahead._free_ahead_shortfall(), 32)


class TestRoomDemandOnCopyAhead(CustomTestCase):
    """``WriteBackCopyAhead.room_demand_tokens``: a window and a free-ahead target
    for one request; 0 leaves both as they were."""

    def setUp(self):
        _install_copy_ahead(self)

    def _cache(self, *, copy_ahead_tokens: int):
        cache, allocator = _build_cache()
        controller = _attach_write_back(cache, copy_ahead_tokens=copy_ahead_tokens)
        nodes = [_insert(cache, allocator, [i + 1] * 8) for i in range(7)]
        return cache, allocator, controller, nodes

    def test_the_window_covers_the_room_still_to_be_freed(self):
        cache, allocator, controller, nodes = self._cache(copy_ahead_tokens=8)
        copy_ahead = cache._write_back_copy_ahead
        # 8 free; a load that needs 32 has 24 still to free: three victims.
        copy_ahead.room_demand_tokens = 32

        cache.check_hicache_events()

        self.assertEqual(copy_ahead.pending_node_ids, set(nodes[:3]))
        self.assertEqual(controller.waits, [])
        controller.land_all()
        cache.check_hicache_events()
        self.assertEqual([n for n in nodes if _node(cache, n).evicted], nodes[:3])
        self.assertEqual(allocator.available_size(), 32)
        # The room is free: the window is its own size again.
        cache.check_hicache_events()
        self.assertEqual(copy_ahead.pending_node_ids, set(nodes[3:4]))

    def test_no_demand_keeps_the_window_and_demotes_nothing(self):
        cache, allocator, controller, nodes = self._cache(copy_ahead_tokens=8)
        copy_ahead = cache._write_back_copy_ahead
        self.assertEqual(copy_ahead.room_demand_tokens, 0)
        self.assertEqual(copy_ahead.free_target_tokens(), 0)

        with patch.object(
            copy_ahead, "free_ahead", wraps=copy_ahead.free_ahead
        ) as walk:
            cache.check_hicache_events()
            controller.land_all()
            cache.check_hicache_events()
        walk.assert_not_called()
        self.assertEqual(copy_ahead.pending_node_ids, set())
        self.assertEqual([n for n in nodes if _node(cache, n).evicted], [])
        self.assertTrue(cache.tree_core.is_backuped(nodes[0]))
        self.assertFalse(cache.tree_core.is_backuped(nodes[1]))

    def test_the_larger_of_the_reserve_and_the_room_is_kept_free(self):
        cache, allocator, controller, nodes = self._cache(copy_ahead_tokens=16)
        copy_ahead = cache._write_back_copy_ahead
        copy_ahead.free_ahead_tokens = 16
        copy_ahead.room_demand_tokens = 12
        self.assertEqual(copy_ahead.free_target_tokens(), 16)
        copy_ahead.room_demand_tokens = 24
        self.assertEqual(copy_ahead.free_target_tokens(), 24)


class TestAdmissionHook(CustomTestCase):
    """``PrefillAdder.add_one_req`` asks the deferral just before the budget's
    ``prepare_load_back``, and a passed-over request has taken nothing."""

    def setUp(self):
        _install_copy_ahead(self)

    def _host_only_prefix(self):
        """A cache whose [1] * 8 prefix is on host only, and a request extending it."""
        cache, allocator = _build_cache()
        controller = _attach_write_back(cache)
        prefix = _insert(cache, allocator, [1] * 8)
        cache.check_hicache_events()
        controller.land_all()
        cache.check_hicache_events()
        cache.evict(EvictParams(num_tokens=8))
        self.assertTrue(_node(cache, prefix).evicted)
        req = Req(
            rid="host-hit",
            origin_input_text="",
            origin_input_ids=array("q", [1] * 8 + [7] * 4),
            sampling_params=SamplingParams(temperature=0, max_new_tokens=1),
        )
        req.init_next_round_input(cache)
        self.assertEqual((req.prefix_len, req.host_hit_length), (0, 8))
        adder = PrefillAdder(
            page_size=1,
            tree_cache=cache,
            token_to_kv_pool_allocator=allocator,
            running_batch=None,
            new_token_ratio=1.0,
            rem_input_tokens=100,
            rem_chunk_tokens=None,
        )
        return cache, allocator, controller, prefix, req, adder

    def test_without_a_deferral_the_adder_has_none(self):
        self.assertIsNone(PrefillAdder.host_load_deferral)

    def test_a_passed_over_request_takes_nothing_and_ends_no_pass(self):
        cache, allocator, controller, prefix, req, adder = self._host_only_prefix()
        free = allocator.available_size()
        deferral = Mock()
        deferral.should_defer_load.return_value = True
        adder.host_load_deferral = deferral

        with patch.object(
            adder.memory_budget, "prepare_load_back", return_value=False
        ) as prepare:
            result = adder.add_one_req(req, False, None)

        self.assertIs(result, AddReqResult.OTHER)
        prepare.assert_not_called()
        deferral.should_defer_load.assert_called_once()
        args, kwargs = deferral.should_defer_load.call_args
        self.assertEqual(args, (adder, req))
        self.assertEqual(kwargs["host_load_tokens"], 8)
        self.assertEqual(kwargs["load_budget"]["extend_input_len"], 4)
        # Nothing loaded, allocated, locked or admitted.
        self.assertEqual(adder.can_run_list, [])
        self.assertEqual(req.host_loaded_length, 0)
        self.assertEqual(req.prefix_len, 0)
        self.assertEqual(allocator.available_size(), free)
        self.assertEqual(cache.ongoing_load_back, {})
        self.assertTrue(_node(cache, prefix).evicted)
        self.assertTrue(
            all(cd.lock_ref == 0 for cd in _node(cache, prefix).component_data)
        )

    def test_a_request_not_passed_over_reaches_the_unmodified_path(self):
        cache, allocator, controller, prefix, req, adder = self._host_only_prefix()
        deferral = Mock()
        deferral.should_defer_load.return_value = False
        adder.host_load_deferral = deferral

        with patch.object(
            adder.memory_budget, "prepare_load_back", return_value=False
        ) as prepare:
            result = adder.add_one_req(req, False, None)

        deferral.should_defer_load.assert_called_once()
        prepare.assert_called_once()
        self.assertIs(result, AddReqResult.NO_TOKEN)

    def _fresh_request(self):
        """A cache with nothing cached and a request of 4 new tokens, no host load."""
        cache, allocator = _build_cache()
        _attach_write_back(cache)
        req = Req(
            rid="fresh",
            origin_input_text="",
            origin_input_ids=array("q", [7] * 4),
            sampling_params=SamplingParams(temperature=0, max_new_tokens=1),
        )
        req.init_next_round_input(cache)
        self.assertEqual((req.prefix_len, req.host_hit_length), (0, 0))
        adder = PrefillAdder(
            page_size=1,
            tree_cache=cache,
            token_to_kv_pool_allocator=allocator,
            running_batch=None,
            new_token_ratio=1.0,
            rem_input_tokens=100,
            rem_chunk_tokens=None,
        )
        return cache, allocator, req, adder

    def test_an_extend_passed_over_takes_nothing_and_ends_no_pass(self):
        cache, allocator, req, adder = self._fresh_request()
        free = allocator.available_size()
        deferral = Mock()
        deferral.should_defer_extend.return_value = True
        adder.host_load_deferral = deferral

        with patch.object(adder, "_commit_prefill_admission") as commit:
            result = adder.add_one_req(req, False, None)

        self.assertIs(result, AddReqResult.OTHER)
        commit.assert_not_called()
        deferral.should_defer_load.assert_not_called()
        deferral.should_defer_extend.assert_called_once()
        args, kwargs = deferral.should_defer_extend.call_args
        self.assertEqual(args, (adder, req))
        self.assertEqual(kwargs, {"extend_len": 4, "is_chunked": False})
        # Nothing allocated, locked or admitted.
        self.assertEqual(adder.can_run_list, [])
        self.assertEqual(allocator.available_size(), free)
        self.assertEqual(cache.ongoing_load_back, {})

    def test_an_extend_not_passed_over_reaches_the_unmodified_path(self):
        cache, allocator, req, adder = self._fresh_request()
        deferral = Mock()
        deferral.should_defer_extend.return_value = False
        adder.host_load_deferral = deferral

        with patch.object(adder, "_commit_prefill_admission") as commit:
            adder.add_one_req(req, False, None)

        deferral.should_defer_extend.assert_called_once()
        commit.assert_called_once()

    def test_a_request_with_a_host_load_is_not_asked_about_its_extend(self):
        cache, allocator, controller, prefix, req, adder = self._host_only_prefix()
        deferral = Mock()
        deferral.should_defer_load.return_value = False
        adder.host_load_deferral = deferral

        with patch.object(adder.memory_budget, "prepare_load_back", return_value=False):
            adder.add_one_req(req, False, None)

        deferral.should_defer_load.assert_called_once()
        deferral.should_defer_extend.assert_not_called()

    def test_the_real_deferral_passes_over_a_load_that_must_evict(self):
        cache, allocator, controller, prefix, req, adder = self._host_only_prefix()
        # Fill the device: 4 tokens stay free, the load needs 8.
        nodes = [_insert(cache, allocator, [i + 2] * 8) for i in range(7)]
        nodes.append(_insert(cache, allocator, [9] * 4))
        self.assertEqual(allocator.available_size(), 4)
        req.init_next_round_input(cache)
        self.assertEqual((req.prefix_len, req.host_hit_length), (0, 8))
        deferral = HostLoadDeferral(
            cache=cache, copy_ahead=cache._write_back_copy_ahead, max_batches=4
        )
        deferral.begin_pass()
        adder.host_load_deferral = deferral

        with patch.object(
            adder.memory_budget, "prepare_load_back", return_value=False
        ) as prepare:
            result = adder.add_one_req(req, False, None)

        self.assertIs(result, AddReqResult.OTHER)
        prepare.assert_not_called()
        self.assertTrue(deferral.take_deferred(req))
        # The victims' copies are in flight, nobody waited, nothing left the device.
        self.assertEqual(cache._write_back_copy_ahead.room_demand_tokens, 8)
        self.assertEqual(len(cache._write_back_copy_ahead.pending_node_ids), 2)
        self.assertEqual(controller.waits, [])
        self.assertEqual([n for n in nodes if _node(cache, n).evicted], [])


class TestDeferredHostPrefix(CustomTestCase):
    """What a passed-over request waits for is kept: its matched host prefix is
    host-locked from the pass that passes it over until it is admitted, leaves the
    queue, or the cache is reset; and the pins never wedge the host tier."""

    def setUp(self):
        _install_copy_ahead(self)

    def _host_prefix_and_full_device(self, **deferral_kwargs):
        """A [1] * 8 prefix on host only and unpinned, a device with 4 tokens
        free, a real request extending the prefix, and a real adder with the
        deferral, whose pass has begun."""
        cache, allocator = _build_cache()
        controller = _attach_write_back(cache)
        prefix = _insert(cache, allocator, [1] * 8)
        cache.check_hicache_events()
        controller.land_all()
        cache.check_hicache_events()
        cache.evict(EvictParams(num_tokens=8))
        # The window lets go of the copy of a node that left the device.
        cache.check_hicache_events()
        self.assertTrue(_node(cache, prefix).evicted)
        self.assertEqual(self._host_locks(cache, prefix), 0)
        nodes = [_insert(cache, allocator, [i + 2] * 8) for i in range(7)]
        nodes.append(_insert(cache, allocator, [9] * 4))
        self.assertEqual(allocator.available_size(), 4)
        req = Req(
            rid="host-hit",
            origin_input_text="",
            origin_input_ids=array("q", [1] * 8 + [7] * 4),
            sampling_params=SamplingParams(temperature=0, max_new_tokens=1),
        )
        req.init_next_round_input(cache)
        self.assertEqual((req.prefix_len, req.host_hit_length), (0, 8))
        adder = PrefillAdder(
            page_size=1,
            tree_cache=cache,
            token_to_kv_pool_allocator=allocator,
            running_batch=None,
            new_token_ratio=1.0,
            rem_input_tokens=100,
            rem_chunk_tokens=None,
        )
        deferral = HostLoadDeferral(
            cache=cache,
            copy_ahead=cache._write_back_copy_ahead,
            max_batches=4,
            **deferral_kwargs,
        )
        adder.host_load_deferral = deferral
        deferral.begin_pass([req])
        return cache, allocator, controller, prefix, req, adder, deferral

    @staticmethod
    def _host_locks(cache, node_id) -> int:
        return _node(cache, node_id).component_data[FULL].host_lock_ref

    def _pass_over(self, adder, deferral, req) -> None:
        """One ``add_one_req`` that passes ``req`` over for its host load, after
        the match the scheduler makes on every pass."""
        req.init_next_round_input(adder.tree_cache)
        with patch.object(
            adder.memory_budget, "prepare_load_back", return_value=False
        ) as prepare:
            result = adder.add_one_req(req, False, None)
        self.assertIs(result, AddReqResult.OTHER)
        prepare.assert_not_called()
        self.assertTrue(deferral.take_deferred(req))

    def _host_hit(self, cache, req) -> int:
        req.init_next_round_input(cache)
        return req.host_hit_length

    def test_the_prefix_of_a_passed_over_request_survives_host_pressure(self):
        (cache, allocator, controller, prefix, req, adder, deferral) = (
            self._host_prefix_and_full_device()
        )
        self._pass_over(adder, deferral, req)
        deferral.end_pass([], [req])

        # Pinned by the deferral alone: the adder's own host lock is gone.
        self.assertEqual(deferral.num_pinned, 1)
        self.assertEqual(self._host_locks(cache, prefix), 1)
        self.assertEqual(deferral.stats.pins_taken, 1)
        # Device pages are not held: nothing of the request is on device.
        self.assertTrue(
            all(cd.lock_ref == 0 for cd in _node(cache, prefix).component_data)
        )

        # Host pressure: an eviction of everything the host tier may give up.
        self.assertEqual(cache.evict_host(KV_SIZE), 0)
        self.assertEqual(self._host_hit(cache, req), 8)
        self.assertEqual(deferral.stats.lost_prefix, 0)

    def test_an_unpinned_host_prefix_is_what_host_pressure_takes(self):
        """The premise of the test above: without the pin the prefix goes."""
        (cache, allocator, controller, prefix, req, adder, deferral) = (
            self._host_prefix_and_full_device()
        )
        self.assertEqual(cache.evict_host(KV_SIZE), 8)
        self.assertEqual(self._host_hit(cache, req), 0)

    def test_the_pin_is_released_when_the_request_is_admitted(self):
        (cache, allocator, controller, prefix, req, adder, deferral) = (
            self._host_prefix_and_full_device()
        )
        self._pass_over(adder, deferral, req)
        deferral.end_pass([], [req])
        self.assertEqual(self._host_locks(cache, prefix), 1)

        # The pass that admits it: the pin is held through the admission and
        # released at the end of the pass.
        deferral.begin_pass([req])
        self.assertEqual(self._host_locks(cache, prefix), 1)
        deferral.end_pass([req], [req])

        self.assertEqual(deferral.num_pinned, 0)
        self.assertEqual(deferral.num_pending, 0)
        self.assertEqual(self._host_locks(cache, prefix), 0)
        stats = deferral.stats
        self.assertEqual((stats.pins_taken, stats.pins_released), (1, 1))
        self.assertEqual(stats.admitted, 1)

    def test_the_pin_is_released_when_the_request_leaves_the_queue(self):
        for at_end_of_pass in (False, True):
            (cache, allocator, controller, prefix, req, adder, deferral) = (
                self._host_prefix_and_full_device()
            )
            self._pass_over(adder, deferral, req)
            deferral.end_pass([], [req])
            self.assertEqual(self._host_locks(cache, prefix), 1)

            # Aborted while queued: the next pass does not find it.
            if at_end_of_pass:
                deferral.begin_pass()
                self.assertEqual(self._host_locks(cache, prefix), 1)
                deferral.end_pass([], [])
            else:
                # Also a pass that returns before the admission loop.
                deferral.begin_pass([])

            self.assertEqual(deferral.num_pinned, 0)
            self.assertEqual(deferral.num_pending, 0)
            self.assertEqual(self._host_locks(cache, prefix), 0)
            stats = deferral.stats
            self.assertEqual((stats.pins_taken, stats.pins_released), (1, 1))
            self.assertEqual(stats.left_queue, 1)

    def test_a_request_passed_over_again_is_not_pinned_twice(self):
        (cache, allocator, controller, prefix, req, adder, deferral) = (
            self._host_prefix_and_full_device()
        )
        other = _req("other")
        self._pass_over(adder, deferral, req)
        deferral.end_pass([other], [req, other])
        deferral.begin_pass([req, other])
        self._pass_over(adder, deferral, req)
        deferral.end_pass([other], [req, other])

        self.assertEqual(self._host_locks(cache, prefix), 1)
        self.assertEqual(deferral.stats.pins_taken, 1)
        self.assertEqual(deferral.stats.deferrals, 2)

    def test_a_cache_reset_releases_the_pins_first(self):
        (cache, allocator, controller, prefix, req, adder, deferral) = (
            self._host_prefix_and_full_device()
        )
        defer_module._release_pins_before_reset(cache, deferral)
        self._pass_over(adder, deferral, req)
        deferral.end_pass([], [req])
        seen = []

        def upstream(reset_cache):
            # The nodes still exist here, and nothing of the deferral holds them.
            seen.append((deferral.num_pinned, self._host_locks(cache, prefix)))

        with patch.object(UnifiedRadixCache, "reset", side_effect=upstream) as reset:
            cache.reset()

        reset.assert_called_once_with(cache)
        self.assertEqual(seen, [(0, 0)])
        self.assertEqual(deferral.stats.pins_released, 1)
        # The request is still queued and known; a later pass-over pins it again.
        self.assertEqual(deferral.num_pending, 1)

    def test_pins_are_dropped_and_nobody_is_passed_over_when_the_host_is_stuck(self):
        (cache, allocator, controller, prefix, req, adder, deferral) = (
            self._host_prefix_and_full_device()
        )
        other = _req("other")
        self._pass_over(adder, deferral, req)
        deferral.end_pass([other], [req, other])
        self.assertEqual(deferral.num_pinned, 1)

        # Everything on host is pinned or in flight, and no page is free.
        controller.host.used = controller.host.capacity
        self.assertEqual(len(cache.tree_core.evictable_host_leaves), 0)
        deferral.begin_pass([req, other])

        self.assertEqual(deferral.num_pinned, 0)
        self.assertEqual(self._host_locks(cache, prefix), 0)
        self.assertEqual(deferral.stats.pins_dropped_stuck, 1)
        # The unmodified path in this pass, not another wait.
        req.init_next_round_input(cache)
        with patch.object(
            adder.memory_budget, "prepare_load_back", return_value=False
        ) as prepare:
            result = adder.add_one_req(req, False, None)
        prepare.assert_called_once()
        self.assertIs(result, AddReqResult.NO_TOKEN)
        self.assertFalse(deferral.take_deferred(req))

    def test_a_window_copy_the_host_had_no_room_for_drops_the_pins(self):
        (cache, allocator, controller, prefix, req, adder, deferral) = (
            self._host_prefix_and_full_device()
        )
        other = _req("other")
        self._pass_over(adder, deferral, req)
        deferral.end_pass([other], [req, other])

        cache._write_back_copy_ahead.num_host_full += 1
        deferral.begin_pass([req, other])

        self.assertEqual(deferral.num_pinned, 0)
        self.assertEqual(deferral.stats.pins_dropped_stuck, 1)
        # Seen once: the next pass may pass over, and pin, again.
        deferral.end_pass([other], [req, other])
        deferral.begin_pass([req, other])
        self._pass_over(adder, deferral, req)
        self.assertEqual(deferral.num_pinned, 1)

    def test_a_request_that_lost_its_prefix_while_passed_over_is_counted(self):
        (cache, allocator, controller, prefix, req, adder, deferral) = (
            self._host_prefix_and_full_device()
        )
        other = _req("other")
        self._pass_over(adder, deferral, req)
        deferral.end_pass([other], [req, other])
        # What the pin prevents, forced: the pins are dropped (as with the host
        # tier stuck), then host pressure.
        deferral.release_all_pins()
        self.assertEqual(cache.evict_host(KV_SIZE), 8)
        self.assertEqual(self._host_hit(cache, req), 0)

        # No host load is left: the adder asks about its extend.
        deferral.begin_pass([req, other])
        self.assertFalse(
            deferral.should_defer_extend(adder, req, extend_len=12, is_chunked=False)
        )
        # Counted once, and apart from a loss under the pin, which stays 0.
        deferral.should_defer_extend(adder, req, extend_len=12, is_chunked=False)
        self.assertEqual(deferral.stats.lost_unpinned, 1)
        self.assertEqual(deferral.stats.lost_prefix, 0)

    def test_the_diag_line_counts_the_pins(self):
        (cache, allocator, controller, prefix, req, adder, deferral) = (
            self._host_prefix_and_full_device()
        )
        from sglang_tpu import cache_wait_diag

        self._pass_over(adder, deferral, req)
        deferral.stats.since -= 2 * defer_module._STATS_LOG_INTERVAL_S
        on_rank = patch.object(cache_wait_diag, "logs_on_this_rank", return_value=True)
        with on_rank, patch.object(defer_module.logger, "info") as info:
            deferral.end_pass([], [req])
        line = info.call_args.args[0] % info.call_args.args[1:]
        self.assertIn("host pins taken 1, released 0, held now 1", line)
        self.assertIn("dropped with the host tier stuck on 0 passes", line)
        self.assertIn("lost their prefix while deferred 0", line)


class TestRoomSparesTheHostTier(CustomTestCase):
    """The copies a room demand adds take free host room only, and a request whose
    room the host tier cannot take that way is not passed over."""

    def setUp(self):
        _install_copy_ahead(self)

    def _queued_prefix_and_full_host(self, **deferral_kwargs):
        """A [1] * 8 prefix on host only, which a queued request no pass has
        matched yet would load; seven device-only leaves of 8 tokens, 8 tokens
        free; a standing window of 8 tokens; and a host tier with 8 tokens free."""
        cache, allocator = _build_cache()
        controller = _attach_write_back(cache, copy_ahead_tokens=8)
        _insert(cache, allocator, [1] * 8)
        cache.check_hicache_events()
        controller.land_all()
        cache.check_hicache_events()
        cache.evict(EvictParams(num_tokens=8))
        cache.check_hicache_events()
        nodes = [_insert(cache, allocator, [i + 2] * 8) for i in range(7)]
        self.assertEqual(allocator.available_size(), 8)
        controller.host.capacity = 16
        self.assertEqual(controller.host.available_size(), 8)
        queued = Req(
            rid="queued",
            origin_input_text="",
            origin_input_ids=array("q", [1] * 8 + [7] * 4),
            sampling_params=SamplingParams(temperature=0, max_new_tokens=1),
        )
        deferral = HostLoadDeferral(
            cache=cache,
            copy_ahead=cache._write_back_copy_ahead,
            max_batches=4,
            **deferral_kwargs,
        )
        return cache, allocator, controller, nodes, queued, deferral

    def _host_hit(self, cache, req) -> int:
        req.init_next_round_input(cache)
        return req.host_hit_length

    @staticmethod
    def _defer(deferral, adder, req, *, tokens: int) -> bool:
        return deferral.should_defer_load(
            adder, req, load_budget=dict(_BUDGET), host_load_tokens=tokens
        )

    def test_a_room_the_host_cannot_take_is_refused_and_nothing_moves(self):
        cache, allocator, controller, nodes, queued, deferral = (
            self._queued_prefix_and_full_host()
        )
        copy_ahead = cache._write_back_copy_ahead
        self.assertTrue(copy_ahead.demand_spares_host)
        adder = _stub_adder(cache, allocator)
        x = _req("x")
        deferral.begin_pass([x])

        # 32 tokens to load, 8 free: 24 to free, three victims, the first inside
        # the standing window. The other two need 16 tokens of host room; 8 are
        # free and the rest would come out of the queued request's prefix.
        self.assertFalse(self._defer(deferral, adder, x, tokens=32))

        self.assertEqual(deferral.stats.refused_host, 1)
        self.assertEqual(deferral.num_pending, 0)
        self.assertEqual(copy_ahead.room_demand_tokens, 0)
        self.assertEqual(copy_ahead.pending_node_ids, set())
        self.assertEqual(controller.host.available_size(), 8)
        self.assertEqual(self._host_hit(cache, queued), 8)

    def test_a_room_inside_the_standing_window_is_not_refused(self):
        cache, allocator, controller, nodes, queued, deferral = (
            self._queued_prefix_and_full_host()
        )
        copy_ahead = cache._write_back_copy_ahead
        adder = _stub_adder(cache, allocator)
        x = _req("x")
        deferral.begin_pass([x])

        # 16 to load, 8 free: one victim, which the standing window copies anyway.
        self.assertTrue(self._defer(deferral, adder, x, tokens=16))

        self.assertEqual(deferral.stats.refused_host, 0)
        self.assertEqual(copy_ahead.pending_node_ids, set(nodes[:1]))
        self.assertEqual(self._host_hit(cache, queued), 8)

    def test_with_the_switch_on_the_room_evicts_from_the_host_tier(self):
        cache, allocator, controller, nodes, queued, deferral = (
            self._queued_prefix_and_full_host(room_evicts_host=True)
        )
        copy_ahead = cache._write_back_copy_ahead
        self.assertFalse(copy_ahead.demand_spares_host)
        adder = _stub_adder(cache, allocator)
        x = _req("x")
        deferral.begin_pass([x])

        self.assertTrue(self._defer(deferral, adder, x, tokens=32))

        # The second victim's copy took the queued request's prefix out of host.
        self.assertEqual(deferral.stats.refused_host, 0)
        self.assertEqual(copy_ahead.pending_node_ids, set(nodes[:2]))
        self.assertEqual(self._host_hit(cache, queued), 0)

    def test_a_demand_copy_is_issued_into_free_host_room_only(self):
        cache, allocator, controller, nodes, queued, deferral = (
            self._queued_prefix_and_full_host()
        )
        copy_ahead = cache._write_back_copy_ahead
        # The window itself, whatever asked: a demand of 32 with 8 free.
        copy_ahead.room_demand_tokens = 32
        self.assertEqual(copy_ahead.demand_host_tokens(), 16)

        cache.check_hicache_events()

        # The standing window's victim is copied into the 8 free tokens; the two
        # the demand adds are left to their own eviction.
        self.assertEqual(copy_ahead.pending_node_ids, set(nodes[:1]))
        self.assertEqual(copy_ahead.num_copies_spared, 2)
        self.assertEqual(copy_ahead.num_host_full, 0)
        self.assertEqual(self._host_hit(cache, queued), 8)

    def test_without_a_demand_the_window_evicts_from_the_host_as_before(self):
        cache, allocator, controller, nodes, queued, deferral = (
            self._queued_prefix_and_full_host()
        )
        copy_ahead = cache._write_back_copy_ahead
        copy_ahead.copy_ahead_tokens = 16

        cache.check_hicache_events()

        # Both victims are inside the standing window: its copies are unchanged.
        self.assertEqual(copy_ahead.pending_node_ids, set(nodes[:2]))
        self.assertEqual(copy_ahead.num_copies_spared, 0)
        self.assertEqual(self._host_hit(cache, queued), 0)


class TestBusyCopyChannel(CustomTestCase):
    """No new room is asked for while the window has more copies in flight than
    the threshold; a request already passed over is not affected."""

    def setUp(self):
        _install_copy_ahead(self)

    def _full_device(self, **deferral_kwargs):
        cache, allocator = _build_cache()
        controller = _attach_write_back(cache)
        nodes = [_insert(cache, allocator, [i + 1] * 8) for i in range(7)]
        nodes.append(_insert(cache, allocator, [9] * 4))
        deferral = HostLoadDeferral(
            cache=cache,
            copy_ahead=cache._write_back_copy_ahead,
            max_batches=4,
            **deferral_kwargs,
        )
        return cache, allocator, controller, nodes, deferral

    @staticmethod
    def _defer(deferral, adder, req, **kwargs) -> bool:
        return deferral.should_defer_load(
            adder, req, load_budget=dict(_BUDGET), host_load_tokens=8, **kwargs
        )

    def test_the_window_counts_its_copies_in_flight_until_the_reduced_ack(self):
        cache, allocator, controller, nodes, deferral = self._full_device()
        copy_ahead = cache._write_back_copy_ahead
        self.assertEqual(copy_ahead.standing_window_tokens(), 16)
        self.assertEqual(copy_ahead.inflight_copy_tokens(), 0)
        cache.check_hicache_events()
        self.assertEqual(copy_ahead.inflight_copy_tokens(), 16)
        # Landed on this rank is not acknowledged on every rank.
        controller.land_all()
        self.assertEqual(copy_ahead.inflight_copy_tokens(), 16)
        cache.check_hicache_events()
        self.assertEqual(copy_ahead.inflight_copy_tokens(), 0)

    def test_no_new_room_is_asked_for_above_the_threshold(self):
        cache, allocator, controller, nodes, deferral = self._full_device(
            busy_copy_tokens=8
        )
        copy_ahead = cache._write_back_copy_ahead
        adder = _stub_adder(cache, allocator)
        # The standing window's 16 tokens are in flight.
        cache.check_hicache_events()
        x = _req("x")
        deferral.begin_pass([x])

        self.assertFalse(self._defer(deferral, adder, x))

        self.assertEqual(deferral.stats.refused_busy, 1)
        self.assertEqual(deferral.num_pending, 0)
        self.assertEqual(copy_ahead.room_demand_tokens, 0)

        # Acknowledged: the channel is free again.
        controller.land_all()
        cache.check_hicache_events()
        deferral.begin_pass([x])
        # Not refused: its room is asked for (and the acknowledged victims make
        # it at once).
        self.assertFalse(self._defer(deferral, adder, _req("y")))
        self.assertEqual(deferral.stats.refused_busy, 1)
        self.assertEqual(deferral.stats.made_ready, 1)

    def test_the_standing_window_alone_is_not_busy_and_zero_turns_it_off(self):
        for busy_copy_tokens in (None, 0):
            cache, allocator, controller, nodes, deferral = self._full_device(
                busy_copy_tokens=busy_copy_tokens
            )
            adder = _stub_adder(cache, allocator)
            cache.check_hicache_events()
            x = _req("x")
            deferral.begin_pass([x])
            self.assertTrue(self._defer(deferral, adder, x))
            self.assertEqual(deferral.stats.refused_busy, 0)

    def test_a_request_already_passed_over_is_not_refused(self):
        cache, allocator, controller, nodes, deferral = self._full_device(
            busy_copy_tokens=8
        )
        adder = _stub_adder(cache, allocator)
        x, z = _req("x"), _req("z")
        deferral.begin_pass([x, z])
        self.assertTrue(self._defer(deferral, adder, x))
        deferral.end_pass([z], [x, z])

        # Its own room's copies are what is in flight.
        deferral.begin_pass([x, z])
        self.assertTrue(self._defer(deferral, adder, x))
        self.assertEqual(deferral.stats.refused_busy, 0)

    def test_a_chunked_prefill_does_not_start_ahead_of_a_passed_over_load(self):
        cache, allocator, controller, nodes, deferral = self._full_device()
        adder = _stub_adder(cache, allocator)
        deferral.begin_pass()
        # Nothing is passed over yet: a first chunk is admitted.
        self.assertFalse(
            deferral.should_defer_extend(
                adder, _req("w"), extend_len=2, is_chunked=True
            )
        )
        self.assertTrue(self._defer(deferral, adder, _req("x")))

        # Host loads only: an extend is not looked at, unless it would hold the
        # chunk slot ahead of x.
        self.assertFalse(
            deferral.should_defer_extend(
                adder, _req("y"), extend_len=2, is_chunked=False
            )
        )
        self.assertTrue(
            deferral.should_defer_extend(
                adder, _req("c"), extend_len=2, is_chunked=True
            )
        )
        self.assertEqual(deferral.stats.extend_held_back, 1)
        # Likewise a host load whose room is free but that would start a chunked
        # prefill.
        self.assertTrue(
            deferral.should_defer_load(
                adder,
                _req("l"),
                load_budget=dict(_BUDGET),
                host_load_tokens=0,
                is_chunked=True,
            )
        )
        self.assertEqual(deferral.stats.held_back, 1)
        self.assertEqual(deferral.num_pending, 3)


class TestAttach(CustomTestCase):
    """No switch: a write_back P/D prefill gets all of it, nobody else anything."""

    def _scheduler(
        self, *, copy_ahead=True, mode=DisaggregationMode.PREFILL, write_back=True
    ):
        cache, allocator = _build_cache()
        _attach_write_back(cache)
        if not copy_ahead:
            cache._write_back_copy_ahead = None
        if not write_back:
            # The window is kept, to show that the policy alone decides.
            cache.cache_controller.write_policy = "write_through"
            cache.is_write_back = False
        allocator.kv_free_fence = _FakeFence()
        return SimpleNamespace(disaggregation_mode=mode, tree_cache=cache)

    def test_a_write_back_prefill_gets_every_behaviour_by_default(self):
        scheduler = self._scheduler()
        cache = scheduler.tree_cache
        self.assertNotIn("reset", vars(cache))
        self.assertFalse(cache._write_back_copy_ahead.batch_window_backups)
        deferral = attach_host_load_deferral(scheduler)
        self.assertIsInstance(deferral, HostLoadDeferral)
        self.assertEqual((deferral.defer_loads, deferral.defer_extends), (True, True))
        self.assertTrue(deferral.loads_early)
        self.assertTrue(cache._write_back_copy_ahead.batch_window_backups)
        # The tunables' defaults. The room's copies spare the host tier, the
        # window's standing size is the busy threshold, and a cache reset lets
        # go of the pins first.
        self.assertEqual((deferral.max_batches, deferral.ahead_chunks), (4, 4))
        self.assertFalse(deferral.room_evicts_host)
        self.assertTrue(cache._write_back_copy_ahead.demand_spares_host)
        self.assertIsNone(deferral.busy_copy_tokens)
        self.assertIn("reset", vars(cache))

    def test_the_tunables_follow_their_env_vars(self):
        with tpu_envs.SGLANG_TPU_PREFILL_DEFER_ROOM_EVICTS_HOST.override(True):
            with tpu_envs.SGLANG_TPU_PREFILL_DEFER_BUSY_COPY_TOKENS.override(0):
                other = attach_host_load_deferral(self._scheduler())
        self.assertTrue(other.room_evicts_host)
        self.assertEqual(other.busy_copy_tokens, 0)
        with tpu_envs.SGLANG_TPU_PREFILL_DEFER_HOST_LOADS_MAX_BATCHES.override(2):
            self.assertEqual(
                attach_host_load_deferral(self._scheduler()).max_batches, 2
            )
        with tpu_envs.SGLANG_TPU_PREFILL_DEFER_EXTEND_AHEAD_CHUNKS.override(0):
            self.assertEqual(
                attach_host_load_deferral(self._scheduler()).ahead_chunks, 0
            )

    def test_a_bound_of_zero_batches_attaches_a_deferral_that_passes_nobody_over(
        self,
    ):
        # A tuning value, not a switch: the deferral exists and never defers
        # (TestHostLoadDeferral.test_max_batches_zero_never_passes_over).
        with tpu_envs.SGLANG_TPU_PREFILL_DEFER_HOST_LOADS_MAX_BATCHES.override(0):
            scheduler = self._scheduler()
            deferral = attach_host_load_deferral(scheduler)
        self.assertIsInstance(deferral, HostLoadDeferral)
        self.assertEqual(deferral.max_batches, 0)
        cache = scheduler.tree_cache
        adder = _stub_adder(cache, cache.token_to_kv_pool_allocator)
        deferral.begin_pass()
        self.assertFalse(
            deferral.should_defer_load(
                adder, _req("x"), load_budget=dict(_BUDGET), host_load_tokens=64
            )
        )
        self.assertFalse(
            deferral.should_defer_extend(
                adder, _req("y"), extend_len=64, is_chunked=False
            )
        )
        self.assertEqual(cache._write_back_copy_ahead.room_demand_tokens, 0)
        self.assertEqual(cache._write_back_copy_ahead.extend_room_demand_tokens, 0)

    def test_a_policy_other_than_write_back_gets_nothing(self):
        scheduler = self._scheduler(write_back=False)
        cache = scheduler.tree_cache
        with self.assertNoLogs(defer_module.logger, level="INFO"):
            self.assertIsNone(attach_host_load_deferral(scheduler))
        self.assertIn("write_back policy", deferral_unsupported_reason(scheduler))
        self.assertFalse(cache._write_back_copy_ahead.batch_window_backups)
        self.assertNotIn("reset", vars(cache))

    def test_an_engine_that_is_not_a_prefill_gets_nothing(self):
        for mode in (DisaggregationMode.DECODE, DisaggregationMode.NULL):
            scheduler = self._scheduler(mode=mode)
            cache = scheduler.tree_cache
            with self.assertNoLogs(defer_module.logger, level="INFO"):
                self.assertIsNone(attach_host_load_deferral(scheduler))
            self.assertIn("P/D prefill", deferral_unsupported_reason(scheduler))
            self.assertFalse(cache._write_back_copy_ahead.batch_window_backups)
            self.assertNotIn("reset", vars(cache))

    def test_a_write_back_prefill_without_a_precondition_gets_none_and_says_why(
        self,
    ):
        scheduler = self._scheduler(copy_ahead=False)
        with self.assertLogs(defer_module.logger, level="WARNING") as logs:
            self.assertIsNone(attach_host_load_deferral(scheduler))
        self.assertEqual(len(logs.records), 1)
        self.assertIn("copy-ahead", logs.output[0])

        # Without the KV free fence: no deferral, but the window still batches
        # its backups, which need the window only.
        scheduler = self._scheduler()
        cache = scheduler.tree_cache
        cache.token_to_kv_pool_allocator.kv_free_fence = None
        self.assertIn("KV free fence", deferral_unsupported_reason(scheduler))
        with self.assertLogs(defer_module.logger, level="WARNING") as logs:
            self.assertIsNone(attach_host_load_deferral(scheduler))
        self.assertEqual(len(logs.records), 1)
        self.assertTrue(cache._write_back_copy_ahead.batch_window_backups)
        self.assertNotIn("reset", vars(cache))


class TestAllocationReserveAccounting(CustomTestCase):
    """What the deferral tells the copy-ahead window's allocation reserve, and
    what its diag line says of each batch's room."""

    def setUp(self):
        _install_copy_ahead(self)

    _full_device = TestExtendDeferral._full_device

    def test_a_write_back_prefill_keeps_the_reserve_and_nobody_else(self):
        attach = TestAttach._scheduler
        scheduler = attach(self)
        self.assertEqual(
            scheduler.tree_cache._write_back_copy_ahead.reserve_ahead_batches, 0
        )
        attach_host_load_deferral(scheduler)
        self.assertEqual(
            scheduler.tree_cache._write_back_copy_ahead.reserve_ahead_batches, 4
        )

        with tpu_envs.SGLANG_TPU_HICACHE_RESERVE_AHEAD_BATCHES.override(0):
            scheduler = attach(self)
            attach_host_load_deferral(scheduler)
        self.assertEqual(
            scheduler.tree_cache._write_back_copy_ahead.reserve_ahead_batches, 0
        )

        for kwargs in (dict(mode=DisaggregationMode.DECODE), dict(write_back=False)):
            scheduler = attach(self, **kwargs)
            self.assertIsNone(attach_host_load_deferral(scheduler))
            self.assertEqual(
                scheduler.tree_cache._write_back_copy_ahead.reserve_ahead_batches, 0
            )

    def test_each_batch_sizes_the_reserve(self):
        cache, allocator, controller, nodes, deferral = self._full_device(free=8)
        copy_ahead = cache._write_back_copy_ahead
        copy_ahead.reserve_ahead_batches = 3
        deferral.begin_pass()
        # Page size 1: a request of n new tokens makes room for n + 1.
        deferral.end_pass([_extend_req("a", extend=3), _extend_req("b", extend=2)], [])
        deferral.begin_pass()
        deferral.end_pass([_extend_req("c", extend=1)], [])
        # A pass that forms no batch tells nothing.
        deferral.begin_pass()
        deferral.end_pass([], [])

        self.assertEqual(list(copy_ahead._batch_tokens), [7, 2])
        # No eviction was asked for yet: nothing is kept free.
        self.assertEqual(copy_ahead.reserve_target_tokens(FULL), 0)
        copy_ahead.note_eviction({FULL: 4})
        self.assertEqual(copy_ahead.reserve_target_tokens(FULL), 21)

    def test_the_diag_line_says_which_batches_evicted_and_which_waited(self):
        cache, allocator, controller, nodes, deferral = self._full_device(free=8)
        copy_ahead = cache._write_back_copy_ahead
        from sglang_tpu import cache_wait_diag

        # A batch whose allocation evicted and waited for a copy.
        deferral.begin_pass()
        deferral.end_pass([_extend_req("a", extend=3)], [])
        copy_ahead.note_eviction({FULL: 4})
        copy_ahead._evictions_waited_marked += 1
        copy_ahead.num_waits_blocked += 1
        copy_ahead.num_waits_behind_forward += 1
        # One that evicted without waiting, and one served from free room.
        deferral.begin_pass()
        deferral.end_pass([_extend_req("b", extend=3)], [])
        copy_ahead.note_eviction({FULL: 4})
        deferral.begin_pass()
        deferral.end_pass([_extend_req("c", extend=3)], [])
        # Evictions of a pass that forms no batch belong to no batch.
        deferral.begin_pass()
        copy_ahead.note_eviction({FULL: 4})
        deferral.end_pass([], [])
        deferral.begin_pass()

        self.assertEqual(
            (
                deferral.stats.room_batches,
                deferral.stats.room_evicted,
                deferral.stats.room_waited,
            ),
            (3, 2, 1),
        )
        deferral.stats.since -= 2 * defer_module._STATS_LOG_INTERVAL_S
        on_rank = patch.object(cache_wait_diag, "logs_on_this_rank", return_value=True)
        with on_rank, patch.object(defer_module.logger, "info") as info:
            deferral.end_pass([], [])
        line = info.call_args.args[0] % info.call_args.args[1:]
        self.assertIn(
            "room: batches 3, served from free room 1, evicted for room 2, of "
            "those waited for a copy 1; ack waits that blocked 1, of those behind "
            "a running forward 1; reserve of 0 batches: target full 0 / window 0 "
            "tokens",
            line,
        )
        self.assertIn("window reserve dropped 0, below target at 0 polls:", line)
        self.assertIn("nothing freed 0; chunk sharing: chunks capped 0", line)
        self.assertIn("; pending now 0", line)
        # The window restarts: the next line counts from here.
        self.assertEqual(deferral.stats.room_batches, 0)
        self.assertEqual(deferral._seen_reserve[4:], (1, 1))

    def test_the_diag_line_says_how_the_polls_below_the_window_reserve_ended(self):
        cache, allocator, controller, nodes, deferral = self._full_device(free=8)
        copy_ahead = cache._write_back_copy_ahead
        from sglang_tpu import cache_wait_diag

        copy_ahead.reserve_poll_ends["on_its_way"] += 3
        copy_ahead.reserve_poll_ends["no_victim"] += 2
        copy_ahead.reserve_poll_ends["copy_not_issued"] += 1
        lines = []
        for _ in range(2):
            deferral.stats.since -= 2 * defer_module._STATS_LOG_INTERVAL_S
            with (
                patch.object(cache_wait_diag, "logs_on_this_rank", return_value=True),
                patch.object(defer_module.logger, "info") as info,
            ):
                deferral.end_pass([], [])
            lines.append(info.call_args.args[0] % info.call_args.args[1:])
        self.assertIn(
            "below target at 6 polls: the rest on its way 3, the walk covered it "
            "0, the walk stopped at nothing evictable 2, a copy in flight 0, a "
            "copy not issued 1, nothing freed 0; chunk sharing:",
            lines[0],
        )
        # Each line counts from the one before.
        self.assertIn("below target at 0 polls: the rest on its way 0,", lines[1])

    def test_the_diag_line_says_what_chunk_sharing_capped_and_gave_back(self):
        cache, allocator, controller, nodes, deferral = self._full_device(free=8)
        from sglang_tpu import cache_wait_diag

        # A capped chunk a waiting request joined; one nobody joined, which
        # took the cap back after a refusal for memory; one nobody joined
        # that something else had cut, so it took nothing back.
        deferral.note_chunk_cap(unused=False)
        deferral.note_chunk_cap(unused=True, memory_refusal=True, returned_tokens=7168)
        deferral.note_chunk_cap(unused=True, returned_tokens=0)
        deferral.stats.since -= 2 * defer_module._STATS_LOG_INTERVAL_S
        on_rank = patch.object(cache_wait_diag, "logs_on_this_rank", return_value=True)
        with on_rank, patch.object(defer_module.logger, "info") as info:
            deferral.end_pass([], [])
        line = info.call_args.args[0] % info.call_args.args[1:]
        self.assertIn(
            "chunk sharing: chunks capped 3, cap unused 2 (admission ended by a "
            "refusal for memory 1), taken back 1 for 7168 tokens; pending now 0",
            line,
        )
        self.assertEqual(deferral.stats.chunk_caps, 0)


def _enable_loads(controller, allocator) -> None:
    """What the controller's real ``load`` and ``load_detached`` read, and an
    engine whose host-to-device copies complete only when the test says so."""
    controller.load_queue = []
    controller.kv_storage = None
    controller.mem_pool_device_allocator = allocator
    controller.load_dmas = []

    def issue_pool_dmas(op, load):
        assert load
        future = _FakeFuture(controller.waits)
        controller.load_dmas.append((op, future))
        return [future]

    controller._issue_pool_dmas = issue_pool_dmas


class TestEarlyHostLoad(CustomTestCase):
    """Early host loads: once the room of a passed-over request
    is free its host-to-device copy is issued into pages the tree does not name,
    and the pages become its device prefix only at the pass that finds the copy
    acknowledged."""

    _host_locks = staticmethod(TestDeferredHostPrefix._host_locks)
    _pass_over = TestDeferredHostPrefix._pass_over

    def setUp(self):
        _install_copy_ahead(self)

    def _room_made(self, **deferral_kwargs):
        """The fixture of TestDeferredHostPrefix with early loads on: the request
        was passed over in a pass that formed a batch, its room's copies were
        acknowledged and its room is free. The next pass has not begun."""
        (cache, allocator, controller, prefix, req, adder, deferral) = (
            TestDeferredHostPrefix._host_prefix_and_full_device(
                self, load_early=True, **deferral_kwargs
            )
        )
        _enable_loads(controller, allocator)
        # The load of the fixture's 8 tokens is one the cache makes.
        cache.load_back_threshold = 1
        other = _req("other")
        self._pass_over(adder, deferral, req)
        deferral.end_pass([other], [req, other])
        self.assertEqual(deferral.stats.early_issued, 0)
        controller.land_all()
        cache.check_hicache_events()
        self.assertGreaterEqual(allocator.available_size(), 8)
        self.assertEqual(controller.waits, [])
        return cache, allocator, controller, prefix, req, other, adder, deferral

    def _issue(self, fixture):
        """The pass that finds the room free: the copy is issued and the request
        passed over again. Returns the load and the copy's future."""
        cache, allocator, controller, prefix, req, other, adder, deferral = fixture
        deferral.begin_pass([req, other])
        self._pass_over(adder, deferral, req)
        deferral.end_pass([other], [req, other])
        load = deferral._pending[req.rid].early
        self.assertIsNotNone(load)
        (op, future) = controller.load_dmas[-1]
        self.assertIs(load.op, op)
        return load, future

    @staticmethod
    def _tree_device_indices(cache) -> set:
        """Every Full-KV device index a tree node names."""
        indices = set()
        stack = [cache.tree_core.root_node]
        while stack:
            node = stack.pop()
            stack.extend(node.children.values())
            value = node.component_data[FULL].value
            if value is not None:
                # The root's value is a plain list; the other nodes hold tensors.
                indices.update(value.tolist() if hasattr(value, "tolist") else value)
        return indices

    def test_the_copy_is_issued_into_free_pages_the_tree_does_not_name(self):
        fixture = self._room_made()
        cache, allocator, controller, prefix, req, other, adder, deferral = fixture
        free_before = allocator.available_size()
        named_before = self._tree_device_indices(cache)

        load, future = self._issue(fixture)

        # One copy of the 8 host tokens, into 8 pages that were free and that no
        # node names; the prefix is still host-only in the tree.
        self.assertEqual(len(controller.load_dmas), 1)
        targets = set(load.op.device_indices.tolist())
        self.assertEqual(len(targets), 8)
        self.assertEqual(allocator.available_size(), free_before - 8)
        self.assertFalse(targets & named_before)
        self.assertFalse(targets & self._tree_device_indices(cache))
        self.assertTrue(_node(cache, prefix).evicted)
        self.assertTrue(
            torch.equal(
                load.op.host_indices,
                _node(cache, prefix).component_data[FULL].host_value,
            )
        )
        # Outside the forward gate and the tree's load receipts.
        self.assertEqual(controller.load_queue, [])
        self.assertEqual(controller.ack_load_queue, [])
        self.assertEqual(cache.ongoing_load_back, {})
        # The request's pin and the load's own host lock; no device lock yet.
        self.assertEqual(self._host_locks(cache, prefix), 2)
        self.assertEqual(_node(cache, prefix).component_data[FULL].lock_ref, 0)
        # It asked for no room: the next request's room is the one to make.
        self.assertEqual(cache._write_back_copy_ahead.room_demand_tokens, 0)
        self.assertEqual(controller.waits, [])
        stats = deferral.stats
        self.assertEqual((stats.early_issued, stats.early_issued_tokens), (1, 8))
        self.assertEqual(deferral.num_early_in_flight, 1)
        self.assertEqual(deferral.num_pending, 1)

    def test_the_request_is_not_admitted_before_the_reduced_ack(self):
        fixture = self._room_made()
        cache, allocator, controller, prefix, req, other, adder, deferral = fixture
        load, future = self._issue(fixture)

        # A pass with the copy in flight: the poll finds it unfinished, the
        # request is passed over again, a batch is formed without it, and no
        # second copy and no room is asked for.
        deferral.begin_pass([req, other])
        self.assertTrue(_node(cache, prefix).evicted)
        self._pass_over(adder, deferral, req)
        deferral.end_pass([other], [req, other])
        self.assertEqual(len(controller.load_dmas), 1)
        self.assertEqual(deferral.stats.early_deferrals, 1)
        self.assertEqual(cache._write_back_copy_ahead.room_demand_tokens, 0)
        self.assertEqual((req.prefix_len, req.host_hit_length), (0, 8))
        # The batch formed meanwhile names none of the copy's pages.
        self.assertFalse(
            set(load.op.device_indices.tolist()) & self._tree_device_indices(cache)
        )
        self.assertEqual(deferral.stats.early_acked, 0)

        # The copy lands; the next pass commits it before any match.
        future.ready = True
        deferral.begin_pass([req, other])
        node = _node(cache, prefix)
        self.assertFalse(node.evicted)
        self.assertTrue(
            torch.equal(node.component_data[FULL].value, load.op.device_indices)
        )
        self.assertIsNone(node.load_back_pending_id)
        # The load's host lock is gone, the pin stays until the admission, and
        # the prefix is device-locked until then.
        self.assertEqual(self._host_locks(cache, prefix), 1)
        self.assertEqual(node.component_data[FULL].lock_ref, 1)
        req.init_next_round_input(cache)
        self.assertEqual((req.prefix_len, req.host_hit_length), (8, 0))
        deferral.end_pass([req], [req, other])

        self.assertEqual(node.component_data[FULL].lock_ref, 0)
        self.assertEqual(self._host_locks(cache, prefix), 0)
        self.assertEqual(deferral.num_pending, 0)
        self.assertEqual(deferral.num_early_in_flight, 0)
        self.assertEqual(controller.waits, [])
        stats = deferral.stats
        self.assertEqual((stats.early_acked, stats.early_acked_tokens), (1, 8))
        self.assertEqual((stats.early_admitted, stats.early_admitted_pending), (1, 0))
        self.assertEqual((stats.early_released, stats.early_waits), (0, 0))
        self.assertEqual(stats.admitted, 1)

    def test_a_second_request_sees_the_prefix_on_host_while_the_copy_is_pending(
        self,
    ):
        fixture = self._room_made()
        cache, allocator, controller, prefix, req, other, adder, deferral = fixture
        load, future = self._issue(fixture)
        early_pages = load.op.device_indices.clone()

        second = Req(
            rid="second",
            origin_input_text="",
            origin_input_ids=array("q", [1] * 8 + [5] * 4),
            sampling_params=SamplingParams(temperature=0, max_new_tokens=1),
        )
        second.init_next_round_input(cache)
        self.assertEqual((second.prefix_len, second.host_hit_length), (0, 8))

        # It takes the unmodified path: its own load commits pages of its own.
        cache.evict(EvictParams(num_tokens=8))
        own_pages = allocator.alloc(8)
        self.assertIsNotNone(own_pages)
        self.assertFalse(set(own_pages.tolist()) & set(early_pages.tolist()))
        kv_xfer, comp_xfers = cache.tree_core.build_load_back_spec(prefix)
        cache._commit_load_back(prefix, own_pages, kv_xfer, comp_xfers)
        cache.tree_core.finish_load_back(prefix)
        free_before = allocator.available_size()

        # At the ack the tree no longer asks for what was copied: the early
        # pages go back, and the node keeps the other load's pages.
        future.ready = True
        deferral.begin_pass([req, other])
        node = _node(cache, prefix)
        self.assertTrue(torch.equal(node.component_data[FULL].value, own_pages))
        self.assertEqual(allocator.available_size(), free_before + 8)
        self.assertEqual(self._host_locks(cache, prefix), 1)
        self.assertEqual(node.component_data[FULL].lock_ref, 0)
        stats = deferral.stats
        self.assertEqual((stats.early_acked, stats.early_released), (0, 1))
        # The first request finds the prefix on device and is admitted as any.
        req.init_next_round_input(cache)
        self.assertEqual((req.prefix_len, req.host_hit_length), (8, 0))
        deferral.end_pass([req], [req, other])
        self.assertEqual((stats.early_admitted, stats.early_admitted_pending), (0, 0))
        self.assertEqual(deferral.num_early_in_flight, 0)

    def test_a_request_that_leaves_the_queue_releases_the_pages_after_the_ack(self):
        fixture = self._room_made()
        cache, allocator, controller, prefix, req, other, adder, deferral = fixture
        free_before = allocator.available_size()
        load, future = self._issue(fixture)

        # Aborted while its copy is in flight: the request and its pin go, the
        # pages and the host pages the copy reads stay until the ack.
        deferral.begin_pass([other])
        self.assertEqual(deferral.num_pending, 0)
        self.assertEqual(deferral.num_early_in_flight, 1)
        self.assertEqual(allocator.available_size(), free_before - 8)
        self.assertEqual(self._host_locks(cache, prefix), 1)
        cache.evict_host(KV_SIZE)
        self.assertTrue(
            torch.equal(
                _node(cache, prefix).component_data[FULL].host_value,
                load.op.host_indices,
            )
        )
        deferral.end_pass([other], [other])

        future.ready = True
        deferral.begin_pass([other])
        self.assertEqual(deferral.num_early_in_flight, 0)
        self.assertEqual(allocator.available_size(), free_before)
        self.assertEqual(self._host_locks(cache, prefix), 0)
        self.assertTrue(_node(cache, prefix).evicted)
        self.assertEqual(controller.waits, [])
        stats = deferral.stats
        self.assertEqual((stats.early_released, stats.early_acked), (1, 0))
        self.assertEqual(stats.left_queue, 1)

    def test_a_committed_prefix_whose_request_leaves_stays_in_the_cache_unlocked(
        self,
    ):
        fixture = self._room_made()
        cache, allocator, controller, prefix, req, other, adder, deferral = fixture
        load, future = self._issue(fixture)
        future.ready = True
        deferral.begin_pass([req, other])
        self.assertEqual(_node(cache, prefix).component_data[FULL].lock_ref, 1)
        deferral.end_pass([other], [req, other])

        deferral.begin_pass([other])
        node = _node(cache, prefix)
        self.assertFalse(node.evicted)
        self.assertEqual(node.component_data[FULL].lock_ref, 0)
        self.assertEqual(self._host_locks(cache, prefix), 0)
        self.assertEqual(deferral.stats.early_left_cached, 1)
        self.assertEqual(deferral.stats.early_released, 0)

    def test_an_admission_by_another_path_leaves_the_pages_to_the_ack(self):
        fixture = self._room_made()
        cache, allocator, controller, prefix, req, other, adder, deferral = fixture
        free_before = allocator.available_size()
        load, future = self._issue(fixture)

        # A path that could not pass it over admitted it with its copy pending.
        deferral.begin_pass([req, other])
        deferral.end_pass([req], [req, other])
        self.assertEqual(deferral.stats.early_admitted_pending, 1)
        self.assertEqual(deferral.stats.early_admitted, 0)
        self.assertEqual(allocator.available_size(), free_before - 8)
        self.assertTrue(_node(cache, prefix).evicted)

        future.ready = True
        deferral.begin_pass([other])
        self.assertTrue(_node(cache, prefix).evicted)
        self.assertEqual(allocator.available_size(), free_before)
        self.assertEqual(deferral.stats.early_released, 1)
        self.assertEqual(self._host_locks(cache, prefix), 0)

    def test_a_cache_reset_waits_for_the_copy_and_gives_the_pages_back(self):
        fixture = self._room_made()
        cache, allocator, controller, prefix, req, other, adder, deferral = fixture
        defer_module._release_pins_before_reset(cache, deferral)
        free_before = allocator.available_size()
        load, future = self._issue(fixture)
        seen = []

        def upstream(reset_cache):
            # The nodes still exist here; nothing of the deferral holds them,
            # and the copy was waited for before its pages went back.
            seen.append(
                (
                    future.ready,
                    allocator.available_size(),
                    self._host_locks(cache, prefix),
                    deferral.num_early_in_flight,
                )
            )

        with patch.object(UnifiedRadixCache, "reset", side_effect=upstream):
            cache.reset()

        self.assertEqual(seen, [(True, free_before, 0, 0)])
        self.assertEqual(controller.waits, [future])
        self.assertEqual(deferral.stats.early_released, 1)
        self.assertIsNone(deferral._pending[req.rid].early)

    def test_a_reset_unlocks_a_committed_prefix(self):
        fixture = self._room_made()
        cache, allocator, controller, prefix, req, other, adder, deferral = fixture
        load, future = self._issue(fixture)
        future.ready = True
        deferral.begin_pass([req, other])
        self.assertEqual(_node(cache, prefix).component_data[FULL].lock_ref, 1)

        deferral.release_early_loads()

        self.assertEqual(_node(cache, prefix).component_data[FULL].lock_ref, 0)
        self.assertEqual(controller.waits, [])

    def test_at_the_bound_the_copy_is_waited_for_and_the_request_admitted(self):
        fixture = self._room_made()
        cache, allocator, controller, prefix, req, other, adder, deferral = fixture
        # One batch was launched since it was first passed over; the pass that
        # issues the copy launches the second, which is the bound.
        deferral.max_batches = 2
        load, future = self._issue(fixture)
        self.assertEqual(controller.waits, [])

        # The pass that must admit it: the copy the unmodified path would wait
        # for in the forward is waited for at its start, and the request has
        # its prefix on device.
        deferral.begin_pass([req, other])
        self.assertEqual(controller.waits, [future])
        self.assertFalse(_node(cache, prefix).evicted)
        req.init_next_round_input(cache)
        self.assertEqual((req.prefix_len, req.host_hit_length), (8, 0))
        deferral.end_pass([req], [req, other])
        stats = deferral.stats
        self.assertEqual((stats.early_waits, stats.early_acked), (1, 1))
        self.assertEqual((stats.early_admitted, stats.early_admitted_pending), (1, 0))

    def test_a_pass_that_admits_nothing_waits_for_the_copy_before_its_retry(self):
        fixture = self._room_made()
        cache, allocator, controller, prefix, req, other, adder, deferral = fixture
        deferral.begin_pass([req])
        self._pass_over(adder, deferral, req)
        future = controller.load_dmas[-1][1]
        self.assertEqual(controller.waits, [])

        # Nothing else was admitted: the request is tried again in this pass,
        # with the copy it would have issued and waited for already landed.
        self.assertEqual(list(deferral.with_retry(iter(()), adder)), [req])

        self.assertEqual(controller.waits, [future])
        self.assertFalse(_node(cache, prefix).evicted)
        req.init_next_round_input(cache)
        self.assertEqual((req.prefix_len, req.host_hit_length), (8, 0))
        self.assertEqual(deferral.stats.early_waits, 1)

    def test_a_pass_that_passes_nobody_over_waits_for_the_copy_at_its_start(self):
        fixture = self._room_made()
        cache, allocator, controller, prefix, req, other, adder, deferral = fixture
        load, future = self._issue(fixture)

        # The host tier is stuck (a window copy found no host room): every pin
        # goes and this pass passes nobody over. The load's own host lock held
        # until its copy was waited for.
        cache._write_back_copy_ahead.num_host_full += 1
        deferral.begin_pass([req, other])

        self.assertEqual(deferral.stats.pins_dropped_stuck, 1)
        self.assertEqual(controller.waits, [future])
        self.assertFalse(_node(cache, prefix).evicted)
        self.assertEqual(self._host_locks(cache, prefix), 0)
        self.assertEqual(_node(cache, prefix).component_data[FULL].lock_ref, 1)

    def test_targets_that_are_not_free_leave_the_request_to_the_unmodified_path(
        self,
    ):
        fixture = self._room_made()
        cache, allocator, controller, prefix, req, other, adder, deferral = fixture
        free_before = allocator.available_size()
        deferral.begin_pass([req, other])
        req.init_next_round_input(cache)

        with patch.object(deferral._early, "_targets_free", return_value=False):
            passed_over = deferral.should_defer_load(
                adder, req, load_budget=dict(_BUDGET), host_load_tokens=8
            )

        self.assertFalse(passed_over)
        self.assertEqual(controller.load_dmas, [])
        self.assertEqual(allocator.available_size(), free_before)
        self.assertEqual(self._host_locks(cache, prefix), 1)
        self.assertEqual(deferral.stats.early_no_room, 1)
        self.assertEqual(deferral.stats.early_issued, 0)

    def test_a_load_below_the_cache_threshold_is_not_issued(self):
        fixture = self._room_made()
        cache, allocator, controller, prefix, req, other, adder, deferral = fixture
        cache.load_back_threshold = 10
        deferral.begin_pass([req, other])
        req.init_next_round_input(cache)

        self.assertFalse(
            deferral.should_defer_load(
                adder, req, load_budget=dict(_BUDGET), host_load_tokens=8
            )
        )
        self.assertEqual(controller.load_dmas, [])
        self.assertEqual(deferral.stats.early_declined, 1)

    def test_a_request_never_passed_over_gets_no_early_load(self):
        (cache, allocator, controller, prefix, req, adder, deferral) = (
            TestDeferredHostPrefix._host_prefix_and_full_device(self, load_early=True)
        )
        _enable_loads(controller, allocator)
        cache.load_back_threshold = 1
        # The window's copies are acknowledged, and a victim leaves unwaited.
        cache.check_hicache_events()
        controller.land_all()
        cache.check_hicache_events()
        cache.evict(EvictParams(num_tokens=8))
        self.assertGreaterEqual(allocator.available_size(), 8)
        self.assertEqual(controller.waits, [])
        deferral.begin_pass([req])
        req.init_next_round_input(cache)

        self.assertFalse(
            deferral.should_defer_load(
                adder, req, load_budget=dict(_BUDGET), host_load_tokens=8
            )
        )
        self.assertEqual(controller.load_dmas, [])
        self.assertEqual(deferral.stats.early_issued, 0)

    def test_without_early_loads_the_room_free_pass_admits_as_before(self):
        (cache, allocator, controller, prefix, req, adder, deferral) = (
            TestDeferredHostPrefix._host_prefix_and_full_device(self)
        )
        _enable_loads(controller, allocator)
        cache.load_back_threshold = 1
        other = _req("other")
        self._pass_over(adder, deferral, req)
        deferral.end_pass([other], [req, other])
        controller.land_all()
        cache.check_hicache_events()
        self.assertFalse(deferral.loads_early)
        deferral.begin_pass([req, other])
        req.init_next_round_input(cache)

        self.assertFalse(
            deferral.should_defer_load(
                adder, req, load_budget=dict(_BUDGET), host_load_tokens=8
            )
        )
        self.assertEqual(controller.load_dmas, [])
        self.assertEqual(deferral.num_early_in_flight, 0)

    def test_the_diag_line_counts_the_early_loads(self):
        fixture = self._room_made()
        cache, allocator, controller, prefix, req, other, adder, deferral = fixture
        from sglang_tpu import cache_wait_diag

        deferral.stats.reset()
        load, future = self._issue(fixture)
        future.ready = True
        deferral.begin_pass([req, other])
        deferral.stats.since -= 2 * defer_module._STATS_LOG_INTERVAL_S
        on_rank = patch.object(cache_wait_diag, "logs_on_this_rank", return_value=True)
        with on_rank, patch.object(defer_module.logger, "info") as info:
            deferral.end_pass([req], [req, other])
        line = info.call_args.args[0] % info.call_args.args[1:]
        self.assertIn("early loads: issued 1 for 8 tokens", line)
        self.assertIn("acknowledged before admission 1 for 8 tokens", line)
        self.assertIn("admitted with the prefix on device 1", line)
        self.assertIn("admitted while still pending 0", line)
        self.assertIn("released without admission 0", line)
        self.assertIn("in flight now 0", line)


class TestEarlyLoadAttach(CustomTestCase):
    def _scheduler(self):
        cache, allocator = _build_cache()
        _attach_write_back(cache)
        allocator.kv_free_fence = _FakeFence()
        return SimpleNamespace(
            disaggregation_mode=DisaggregationMode.PREFILL, tree_cache=cache
        )

    def test_early_loads_come_with_the_deferral(self):
        self.assertTrue(attach_host_load_deferral(self._scheduler()).loads_early)

    def test_a_cache_that_cannot_issue_them_keeps_the_deferral_without_them(self):
        scheduler = self._scheduler()
        scheduler.tree_cache.cache_controller.kv_storage = object()
        with self.assertLogs(defer_module.logger, level="WARNING") as logs:
            deferral = attach_host_load_deferral(scheduler)
        self.assertEqual(len(logs.records), 1)
        self.assertIn("early host loads are off", logs.output[0])
        self.assertIsInstance(deferral, HostLoadDeferral)
        self.assertEqual((deferral.defer_loads, deferral.defer_extends), (True, True))
        self.assertFalse(deferral.loads_early)


class _RecordingTree:
    """What the unified pool's reclaim and budget read of a tree cache."""

    sliding_window_size = 8

    def __init__(self):
        self.evictions = []

    def supports_prefix_sharing(self) -> bool:
        return True

    def evict(self, params):
        self.evictions.append(params)
        return EvictResult()


class TestUnifiedPoolLoadBackRoom(unittest.TestCase):
    """The unified pool's read-only room test says what its ``prepare_load_back``
    then does: no eviction when ready, an eviction when shared pages are short."""

    def setUp(self):
        for p in (
            patch.object(swa, "_is_tpu", True),
            patch.object(
                swa,
                "TpuPagedTokenToKVPoolAllocator",
                TpuPagedTokenToKVPoolAllocator,
                create=True,
            ),
        ):
            p.start()
            self.addCleanup(p.stop)

    def _allocator(self, total_pages: int = 24, page_size: int = 4):
        # 2 Full + 8 SWA layers: 4 SWA page ids per SWA page, 1 per Full page.
        size = total_pages * page_size
        pool = TpuUnifiedSWAKVPool(
            size=size,
            page_size=page_size,
            dtype=torch.bfloat16,
            full=AttnLayerSpec(head_num=2, head_dim=256, layer_ids=(4, 9)),
            swa=AttnLayerSpec(
                head_num=2, head_dim=256, layer_ids=(0, 1, 2, 3, 5, 6, 7, 8)
            ),
            device="cpu",
        )
        return TpuUnifiedSWATokenToKVPoolAllocator(
            size=size,
            page_size=page_size,
            dtype=torch.bfloat16,
            device="cpu",
            kvcache=pool,
            need_sort=False,
        )

    def test_room_counts_shared_page_ids_and_free_pages_the_fence_does_not_hold(self):
        alloc = self._allocator()
        self.assertEqual(alloc._free_page_count(), 24)
        # 4 Full pages + 2 SWA pages: 4 + 4 * 2 = 12 page ids.
        room = alloc.load_back_room(16, 8, load_full_tokens=8, load_swa_tokens=4)
        self.assertEqual(room, (48, True))
        # More page ids than are free: the reclaim would evict.
        self.assertEqual(
            alloc.load_back_room(40, 16, load_full_tokens=8, load_swa_tokens=4),
            (104, False),
        )

        # 20 of the 24 pages were freed under a running forward: the reclaim sees
        # them as available, but the load's copy targets (2 + 4 page ids) may not
        # be taken from them.
        store = alloc._page_store
        held, store.free_pages = store.free_pages[:20], store.free_pages[20:]
        store.held_pages.push(1, held)
        self.assertEqual(alloc._free_page_count(), 24)
        self.assertEqual(store.unheld_free_pages(), 4)
        self.assertEqual(
            alloc.load_back_room(16, 8, load_full_tokens=8, load_swa_tokens=4),
            (48, False),
        )
        self.assertEqual(
            alloc.load_back_room(16, 8, load_full_tokens=8, load_swa_tokens=0),
            (48, True),
        )

    def test_load_targets_are_free_pages_the_fence_does_not_hold(self):
        alloc = self._allocator()
        # 2 Full pages + 1 SWA page: 2 + 4 page ids of the 24.
        self.assertTrue(alloc.load_targets_free(8, 4))
        self.assertTrue(alloc.load_targets_free(16, 20))
        self.assertFalse(alloc.load_targets_free(20, 20))

        # 20 pages freed under a running forward: never copy targets.
        store = alloc._page_store
        held, store.free_pages = store.free_pages[:20], store.free_pages[20:]
        store.held_pages.push(1, held)
        self.assertEqual(alloc._free_page_count(), 24)
        self.assertFalse(alloc.load_targets_free(8, 4))
        self.assertTrue(alloc.load_targets_free(16, 0))
        self.assertFalse(alloc.load_targets_free(20, 0))

        # Staged pages count unless a reuse guard event covers them (merging
        # them would wait for it).
        staged, store.free_pages = store.free_pages[:2], store.free_pages[2:]
        store.staged_pages.append(staged)
        store.num_staged_pages += 2
        self.assertTrue(alloc.load_targets_free(16, 0))
        alloc.full_attn_allocator._staged_guard_event = object()
        self.assertFalse(alloc.load_targets_free(16, 0))
        self.assertTrue(alloc.load_targets_free(8, 0))

    def test_load_targets_need_the_draft_sidecar_pages_their_window_binds(self):
        alloc = self._allocator()
        page_size = alloc.page_size
        sidecar = _DraftSwaSidecar(
            target_size_full=alloc.size_full,
            draft_size_swa=2 * page_size,
            page_size=page_size,
            dtype=torch.bfloat16,
            device="cpu",
        )
        alloc._draft_swa_sidecar = sidecar
        alloc.swa_attn_allocator._sidecar = sidecar

        # Shared pages are plenty; the sidecar has two pages.
        self.assertTrue(alloc.load_targets_free(8, 2 * page_size))
        self.assertFalse(alloc.load_targets_free(8, 3 * page_size))

        # A window page taken for a load binds a sidecar page, and giving the
        # load's pages back releases it.
        taken = alloc.swa_attn_allocator.alloc(page_size, return_host=True)
        self.assertIsNotNone(taken)
        target_page = int(taken[0]) // page_size
        self.assertGreater(int(sidecar.target_to_draft_page[target_page]), 0)
        self.assertTrue(alloc.load_targets_free(8, page_size))
        self.assertFalse(alloc.load_targets_free(8, 2 * page_size))
        alloc.swa_attn_allocator.free(taken)
        self.assertEqual(int(sidecar.target_to_draft_page[target_page]), 0)
        self.assertTrue(alloc.load_targets_free(8, 2 * page_size))

    def test_extend_room_says_what_the_extend_reclaim_then_does(self):
        alloc = self._allocator()
        tree = _RecordingTree()
        # 2 pages of new tokens: 2 Full + 4 * 2 SWA page ids of the 24.
        self.assertEqual(alloc.extend_room(8), (40, True))
        self.assertEqual(alloc.extend_room(5), (40, True))
        alloc.evict_to_free_tokens(tree, 8)
        self.assertEqual(tree.evictions, [])
        # 5 pages: 25 page ids, one more than there are.
        self.assertEqual(alloc.extend_room(20), (100, False))
        alloc.evict_to_free_tokens(tree, 20)
        self.assertNotEqual(tree.evictions, [])

        # Pages freed under a running forward count: a forward's own allocation
        # may take them, and the reclaim sees them as free.
        store = alloc._page_store
        held, store.free_pages = store.free_pages[:20], store.free_pages[20:]
        store.held_pages.push(1, held)
        self.assertEqual(alloc.extend_room(8), (40, True))
        tree.evictions.clear()
        alloc.evict_to_free_tokens(tree, 8)
        self.assertEqual(tree.evictions, [])

    def test_the_budget_reads_what_its_prepare_load_back_reclaims_for(self):
        alloc = self._allocator()
        tree = _RecordingTree()
        budget = alloc.create_prefill_budget(tree, num_mixed_decode_tokens=0)
        load_budget = dict(
            state_slots=0,
            request_rows=0,
            full_tokens=16,
            extend_input_len=4,
            max_new_tokens=1,
            window_host_hit_lengths={},
            chunk_limit=None,
        )

        target, ready = budget.load_back_room(host_load_tokens=8, **load_budget)
        self.assertTrue(ready)
        self.assertLessEqual(target, alloc.full_available_size())
        self.assertTrue(budget.prepare_load_back(**load_budget))
        self.assertEqual(tree.evictions, [])

        # Take pages until the same demand is short of shared page ids.
        taken = alloc.full_attn_allocator.alloc(
            alloc.full_available_size() - target + alloc.page_size
        )
        self.assertIsNotNone(taken)
        self.assertEqual(
            budget.load_back_room(host_load_tokens=8, **load_budget), (target, False)
        )
        self.assertFalse(budget.prepare_load_back(**load_budget))
        self.assertNotEqual(tree.evictions, [])

        # Demand already admitted in the pass is part of the room.
        alloc.full_attn_allocator.free(taken)
        budget.total_offset += 4 * alloc.page_size
        self.assertEqual(
            budget.load_back_room(host_load_tokens=8, **load_budget)[0],
            target + 4 * alloc.page_size,
        )


if __name__ == "__main__":
    unittest.main()
