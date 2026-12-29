"""Unit tests for the PP prefill load-ahead (sglang_tpu/pp_load_ahead.py).

A real ``UnifiedRadixCache`` on CPU under write_back, with a fake raiden
controller whose copies land only when the test (or a blocking wait) says so.
Covers what a serving run cannot isolate: a queued request's host prefix is on
device before its admission and its batch carries no load, nothing is issued or
waited for outside the result wait, the pin leaves with the request, on a pass
short of memory and after one turn, the victims are the eager path's, a sibling
request reads the prefix only after it landed, and the stages of a pipeline stay
in step although their copies land at different times.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import patch

import torch
from sglang.srt.managers.cache_controller import BatchDoneCounter, HiCacheAck
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin
from sglang.srt.mem_cache.allocator import TokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import (
    EvictParams,
    InsertParams,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, ReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.components import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.test_utils import CustomTestCase
from sglang.test.tree_slots import tree_slots_of

from sglang_tpu import pp_load_ahead as load_ahead_module
from sglang_tpu.pp_load_ahead import (
    PPLoadAhead,
    attach_pp_load_ahead,
    host_prefix_anchor,
    load_ahead_unsupported_reason,
)
from sglang_tpu.raiden_transfer import NOOP_EVENT
from sglang_tpu.tpu_dma_hybrid_cache_controller import (
    TpuDMAHybridCacheController,
)

FULL = ComponentType.FULL
# Above the cache's load_back_threshold: shorter host hits are recomputed.
SEQ = 16


class _Future:
    """A raiden future: ready when the test says; a blocking wait is recorded."""

    def __init__(self, waits: list):
        self.ready = False
        self._waits = waits

    def query(self) -> bool:
        return self.ready

    def synchronize(self) -> None:
        if not self.ready:
            self._waits.append(self)
            self.ready = True


class _HostPool:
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


class _Controller(TpuDMAHybridCacheController):
    """The controller surface the cache's backup, load and ack paths touch."""

    def __init__(self, *, allocator, host_capacity: int):
        self.write_policy = "write_back"
        self.allocator = allocator
        self.enable_storage = False
        self.host = _HostPool(host_capacity)
        self.mem_pool_host = SimpleNamespace(
            anchor_entry=SimpleNamespace(
                host_pool=SimpleNamespace(shared_allocation_domain=None),
                host_evict_fn=None,
            ),
            available_size=self.host.available_size,
            clear=self.host.clear,
        )
        self.layer_done_counter = BatchDoneCounter(num_counters=2)
        self.write_queue: list = []
        self.load_queue: list = []
        self.ack_write_queue: list = []
        self.ack_load_queue: list = []
        self.extra_host_mem_release_queues: dict = {}
        # Blocking waits on a backup, and on a load.
        self.waits: list = []
        self.load_waits: list = []
        self.issues = 0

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
                finish_event=_Future(self.waits),
                node_ids=node_ids,
                num_tokens=num_tokens,
            )
        )

    def load(self, host_indices, priority=None, node_id=-1, extra_pools=None, **_):
        device_indices = self.allocator.alloc(len(host_indices))
        if device_indices is None:
            return None
        self.load_queue.append((host_indices, device_indices, node_id))
        return device_indices

    def start_loading(self) -> int:
        if not self.load_queue:
            return -1
        node_ids = [node_id for _, _, node_id in self.load_queue]
        num_tokens = sum(len(d) for _, d, _ in self.load_queue)
        self.load_queue.clear()
        self.ack_load_queue.append(
            HiCacheAck(
                start_event=NOOP_EVENT,
                finish_event=_Future(self.load_waits),
                node_ids=node_ids,
                num_tokens=num_tokens,
            )
        )
        self.issues += 1
        return self.issues % 2

    def reset(self) -> None:
        for queue in (
            self.write_queue,
            self.load_queue,
            self.ack_write_queue,
            self.ack_load_queue,
        ):
            queue.clear()
        self.layer_done_counter.reset()
        self.host.clear()

    def land_writes(self) -> None:
        for ack in self.ack_write_queue:
            ack.finish_event.ready = True

    def land_loads(self) -> None:
        for ack in self.ack_load_queue:
            ack.finish_event.ready = True


def _build(*, kv_size: int = 4 * SEQ, host_capacity: int = 16 * SEQ):
    set_global_server_args_for_scheduler(ServerArgs(model_path="dummy", page_size=1))
    req_to_token_pool = ReqToTokenPool(
        size=8, max_context_len=128, device="cpu", enable_memory_saver=False
    )
    kv_pool = MHATokenToKVPool(
        size=kv_size,
        page_size=1,
        dtype=torch.bfloat16,
        head_num=2,
        head_dim=64,
        layer_num=2,
        device="cpu",
        enable_memory_saver=False,
    )
    allocator = TokenToKVPoolAllocator(
        size=kv_size,
        dtype=torch.bfloat16,
        device="cpu",
        kvcache=kv_pool,
        need_sort=False,
    )
    cache = UnifiedRadixCache(
        CacheInitParams(
            disable=False,
            req_to_token_pool=req_to_token_pool,
            token_to_kv_pool_allocator=allocator,
            page_size=1,
            tree_slots=tree_slots_of((FULL,)),
            tree_core_backend="python",
        )
    )
    controller = _Controller(allocator=allocator, host_capacity=host_capacity)
    cache.cache_controller = controller
    cache.components[FULL]._full_kv_pool_host = controller.host
    cache.host_pool_group = SimpleNamespace(
        free=lambda indices, pool=None: controller.host.free(indices),
        get_pool=lambda pool: controller.host if pool == PoolName.KV else None,
        reset=controller.host.clear,
    )
    cache.tree_core.set_hicache_enabled()
    cache.tree_core.is_write_back = True
    cache.is_write_back = True
    cache._write_back_copy_ahead = None
    cache.load_back_threshold = 10  # init_hicache's value
    return cache, allocator, controller


def _seq(tag: int, length: int = SEQ) -> list[int]:
    return [tag * 100 + i for i in range(length)]


def _match(cache, tokens):
    return cache.match_prefix(MatchPrefixParams(key=RadixKey(array("q", tokens))))


def _insert(cache, allocator, tokens: list[int]) -> int:
    value = allocator.alloc(len(tokens))
    assert value is not None
    cache.insert(InsertParams(key=RadixKey(array("q", tokens)), value=value))
    return _match(cache, tokens).last_device_node


def _poll(cache, controller) -> None:
    """One HiCache poll with every backup landed (loads land only on request)."""
    controller.land_writes()
    cache.check_hicache_events()


def _to_host(cache, controller, node_id: int) -> None:
    """Evict the least recently used leaf, ``node_id``, to host."""
    cache.evict(EvictParams(num_tokens=SEQ))
    _poll(cache, controller)
    assert cache.tree_core.is_full_device_evicted(node_id)


def _req(tokens: list[int], rid: str = "r") -> Req:
    return Req(
        rid=rid,
        origin_input_text="",
        origin_input_ids=array("q", tokens),
        sampling_params=SamplingParams(temperature=0, max_new_tokens=1),
    )


def _evicted(cache, node_ids) -> tuple:
    return tuple(cache.tree_core.is_full_device_evicted(n) for n in node_ids)


class _Stage:
    """One cache with a host-resident prefix H, three device leaves and a queued
    request that continues H."""

    def __init__(self, *, turn: int = 3, device_leaves: int = 3):
        self.cache, self.allocator, self.controller = _build()
        self.host_tokens = _seq(1)
        self.host_node = _insert(self.cache, self.allocator, self.host_tokens)
        _to_host(self.cache, self.controller, self.host_node)
        self.leaves = [
            _insert(self.cache, self.allocator, _seq(2 + i))
            for i in range(device_leaves)
        ]
        self.req = _req(self.host_tokens + [7, 7, 7])
        self.load_ahead = PPLoadAhead(cache=self.cache, turn=turn)

    def step(self, queue, *, formed=1, blocked=False, result_wait=True) -> int:
        return self.load_ahead.step(
            queue, formed=formed, blocked=blocked, result_wait=result_wait
        )

    def poll(self) -> None:
        _poll(self.cache, self.controller)

    def evict_everything(self) -> None:
        self.cache.evict(EvictParams(num_tokens=self.allocator.size))
        self.poll()


class TestLoadAhead(CustomTestCase):
    def test_logprob_boundary_prevents_speculative_load(self):
        stage = _Stage()
        stage.req.return_logprob = True
        stage.req.logprob_start_len = 0
        self.assertEqual(stage.step([stage.req]), 0)
        self.assertEqual(stage.controller.ack_load_queue, [])

    def test_next_chunk_keeps_room_before_any_eviction(self):
        stage = _Stage()
        stage.load_ahead.reserve_tokens = 4 * SEQ
        before = _evicted(stage.cache, stage.leaves)
        self.assertEqual(stage.step([stage.req]), 0)
        self.assertEqual(stage.load_ahead.num_quota_skips, 1)
        self.assertEqual(stage.load_ahead.num_pins, 0)
        self.assertEqual(_evicted(stage.cache, stage.leaves), before)

    def test_quota_skip_can_load_once_when_a_pinned_leaf_is_released(self):
        stage = _Stage(device_leaves=4)
        locks = [stage.cache.inc_lock_ref(n).to_dec_params() for n in stage.leaves]
        before = _evicted(stage.cache, stage.leaves)
        with patch.object(
            load_ahead_module, "_host_match", wraps=load_ahead_module._host_match
        ) as match:
            for _ in range(3):
                self.assertEqual(stage.step([stage.req]), 0)
            self.assertEqual(match.call_count, 1)
            self.assertEqual(_evicted(stage.cache, stage.leaves), before)
            stage.cache.dec_lock_ref(stage.leaves[0], locks[0])
            self.assertEqual(stage.step([stage.req], blocked=True), 0)
            self.assertEqual(stage.step([stage.req], result_wait=False), 0)
            self.assertEqual(stage.step([stage.req]), 1)
            self.assertEqual(match.call_count, 2)
        stage.load_ahead.land()
        stage.poll()
        self.assertEqual(stage.step([stage.req]), 0)
        self.assertEqual(stage.load_ahead.num_loads, 1)
        self.assertEqual(stage.load_ahead.num_quota_skips, 1)
        self.assertEqual(stage.load_ahead.num_recovered, 1)
        for node, lock in zip(stage.leaves[1:], locks[1:], strict=True):
            stage.cache.dec_lock_ref(node, lock)
        stage.step([])
        stage.cache.sanity_check()

    def test_deferred_load_does_not_survive_departure_or_reset(self):
        stage = _Stage()
        ahead = stage.load_ahead
        ahead.reserve_tokens = 4 * SEQ
        self.assertEqual(stage.step([stage.req]), 0)
        self.assertIn(id(stage.req), ahead._deferred)
        stage.step([])
        self.assertEqual(ahead._deferred, {})
        self.assertEqual(stage.step([stage.req]), 0)
        stage.cache.reset()
        self.assertEqual(stage.step([stage.req]), 0)
        self.assertEqual(ahead._deferred, {})
        self.assertEqual(ahead.num_loads, 0)

    def test_recovery_rechecks_the_current_match_and_never_pins_stale_ids(self):
        stage = _Stage()
        ahead = stage.load_ahead
        ahead.reserve_tokens = 4 * SEQ
        self.assertEqual(stage.step([stage.req]), 0)
        ahead.reserve_tokens = 0
        with patch.object(load_ahead_module, "_host_match", return_value=None) as match:
            self.assertEqual(stage.step([stage.req]), 0)
            self.assertEqual(stage.step([stage.req]), 0)
            self.assertEqual(match.call_count, 1)
        self.assertEqual(ahead.num_pins, 0)
        self.assertEqual(ahead.num_recovered, 0)
        self.assertEqual(stage.controller.ack_load_queue, [])

    def test_pending_request_does_not_block_the_next_candidate_or_loop(self):
        stage = _Stage()
        ahead = stage.load_ahead
        ahead.reserve_tokens = 4 * SEQ
        second = _req(stage.host_tokens + [8], rid="second")
        self.assertEqual(stage.step([stage.req, second], formed=2), 0)
        with patch.object(load_ahead_module, "_host_match", return_value=None) as match:
            self.assertEqual(stage.step([stage.req, second], formed=2), 0)
            match.assert_called_once_with(stage.cache, second)
        # Its earlier estimate would now fit, but the current match is larger.
        ahead.reserve_tokens = 0
        huge = SimpleNamespace(host_hit_length=20 * SEQ, window_host_hit_lengths={})
        with patch.object(load_ahead_module, "_host_match", return_value=huge) as match:
            huge.best_match_node = stage.host_node
            for _ in range(3):
                self.assertEqual(stage.step([stage.req]), 0)
            self.assertEqual(match.call_count, 1)
        self.assertEqual(ahead._deferred, {})
        self.assertEqual(ahead.num_pins, 0)
        self.assertEqual(ahead.num_recovered, 0)
        self.assertEqual(stage.controller.ack_load_queue, [])

    def test_shared_and_separate_swa_are_budgeted(self):
        full = SimpleNamespace(available_size=lambda: 96, held_pages=object())
        swa = SimpleNamespace(
            available_size=lambda: 31, held_pages=object(), _pages_per_id=2
        )
        alloc = SimpleNamespace(full_attn_allocator=full, swa_attn_allocator=swa)
        cache = SimpleNamespace(
            token_to_kv_pool_allocator=alloc,
            page_size=8,
            full_evictable_size=lambda: 0,
            window_evictable_size=lambda pool: 0,
        )
        match = SimpleNamespace(host_hit_length=48, window_host_hit_lengths={"swa": 16})
        self.assertEqual(load_ahead_module._quota(cache, match, 16), 0)
        swa.available_size = lambda: 32
        self.assertEqual(load_ahead_module._quota(cache, match, 16), 80)
        swa.held_pages = full.held_pages
        self.assertEqual(load_ahead_module._quota(cache, match, 16), 48)
        self.assertEqual(load_ahead_module._quota(cache, match, 17), 0)

    def test_a_queued_host_prefix_is_on_device_before_admission(self):
        stage = _Stage()
        cache, controller = stage.cache, stage.controller
        self.assertEqual(_match(cache, stage.req.origin_input_ids).host_hit_length, SEQ)

        self.assertEqual(stage.step([stage.req]), 1)

        # The copy is issued, not waited for, and the nodes are in the tree.
        self.assertEqual(len(controller.ack_load_queue), 1)
        self.assertFalse(controller.ack_load_queue[0].finish_event.ready)
        self.assertEqual(controller.load_waits, [])
        self.assertFalse(cache.tree_core.is_full_device_evicted(stage.host_node))

        # The stage blocks on its own copy before anything reads the tree.
        stage.load_ahead.land()
        self.assertTrue(controller.ack_load_queue[0].finish_event.ready)
        self.assertEqual(len(controller.load_waits), 1)

        # Admission matches the prefix on device: it queues no load, so its batch
        # has nothing to wait for (start_loading: -1, no consumer index).
        stage.poll()
        match = _match(cache, stage.req.origin_input_ids)
        self.assertEqual(match.host_hit_length, 0)
        self.assertEqual(match.device_prefix_len, SEQ)
        self.assertEqual(controller.load_queue, [])
        self.assertEqual(cache.ready_to_load_host_cache(), -1)
        self.assertEqual(stage.load_ahead.num_loads, 1)
        self.assertEqual(stage.load_ahead.num_tokens, SEQ)

    def test_a_landed_copy_costs_land_nothing(self):
        stage = _Stage()
        stage.step([stage.req])
        stage.controller.land_loads()
        stage.load_ahead.land()
        self.assertEqual(stage.controller.load_waits, [])

    def test_nothing_is_issued_without_a_result_wait(self):
        stage = _Stage()
        self.assertEqual(stage.step([stage.req], result_wait=False), 0)
        self.assertEqual(stage.step([stage.req], blocked=True), 0)
        self.assertEqual(stage.controller.ack_load_queue, [])
        self.assertTrue(stage.cache.tree_core.is_full_device_evicted(stage.host_node))
        stage.load_ahead.land()
        self.assertEqual(stage.controller.load_waits, [])
        # The request was not spent: the next result wait loads it.
        self.assertEqual(stage.step([stage.req]), 1)

    def test_a_request_without_a_host_prefix_issues_nothing(self):
        stage = _Stage()
        on_device = _req(_seq(2) + [7], rid="device")
        miss = _req(_seq(9), rid="miss")
        self.assertEqual(stage.step([on_device, miss], formed=2), 0)
        self.assertEqual(stage.controller.ack_load_queue, [])
        self.assertEqual(stage.load_ahead.num_pins, 0)

    def test_only_the_requests_the_next_batch_would_take(self):
        stage = _Stage()
        ahead = _req(_seq(9), rid="ahead")
        # One request formed: only the head of the queue is looked at.
        self.assertEqual(stage.step([ahead, stage.req], formed=1), 0)
        # A new head, two formed: the second place is reached.
        other = _req(_seq(8), rid="other")
        self.assertEqual(stage.step([other, stage.req], formed=2), 1)

    def test_no_load_while_the_load_slots_are_taken(self):
        stage = _Stage()
        stage.controller.ack_load_queue.extend(
            HiCacheAck(
                start_event=NOOP_EVENT,
                finish_event=_Future([]),
                node_ids=[],
                num_tokens=0,
            )
            for _ in range(2)
        )
        self.assertEqual(stage.step([stage.req]), 0)
        self.assertTrue(stage.cache.tree_core.is_full_device_evicted(stage.host_node))

    def test_the_pin_keeps_the_prefix_until_the_request_leaves_the_queue(self):
        stage = _Stage()
        stage.step([stage.req])
        stage.load_ahead.land()
        stage.poll()  # the ack is reaped: the load's own receipt is gone
        self.assertEqual(stage.cache.ongoing_load_back, {})
        self.assertEqual(stage.load_ahead.pinned_node_ids, (stage.host_node,))

        stage.step([stage.req])
        stage.evict_everything()
        self.assertFalse(stage.cache.tree_core.is_full_device_evicted(stage.host_node))
        self.assertEqual(_evicted(stage.cache, stage.leaves), (True, True, True))

        # Aborted, or admitted: it is no longer queued.
        stage.step([])
        self.assertEqual(stage.load_ahead.num_pins, 0)
        self.assertEqual(stage.load_ahead.num_left_queue, 1)
        stage.evict_everything()
        self.assertTrue(stage.cache.tree_core.is_full_device_evicted(stage.host_node))
        stage.cache.sanity_check()

    def test_a_retry_under_the_same_rid_is_a_new_request(self):
        stage = _Stage()
        stage.step([stage.req])
        stage.load_ahead.land()
        stage.poll()
        retry = _req(stage.req.origin_input_ids, rid=stage.req.rid)
        # The old object left the queue: its pin goes; the retry finds the prefix
        # on device and needs no load.
        self.assertEqual(stage.step([retry]), 0)
        self.assertEqual(stage.load_ahead.num_pins, 0)
        self.assertEqual(stage.load_ahead.num_left_queue, 1)
        self.assertEqual(_match(stage.cache, retry.origin_input_ids).host_hit_length, 0)

    def test_the_pin_is_dropped_after_one_turn(self):
        stage = _Stage(turn=2)
        stage.step([stage.req])
        stage.load_ahead.land()
        stage.poll()
        for _ in range(2):
            stage.step([stage.req])
            self.assertEqual(stage.load_ahead.num_pins, 1)
        stage.step([stage.req])
        self.assertEqual(stage.load_ahead.num_pins, 0)
        self.assertEqual(stage.load_ahead.num_expired, 1)

        # Evicted again, it is left to admission: one load-ahead a request.
        stage.evict_everything()
        self.assertTrue(stage.cache.tree_core.is_full_device_evicted(stage.host_node))
        self.assertEqual(stage.step([stage.req]), 0)
        self.assertEqual(stage.load_ahead.num_loads, 1)

    def test_the_pin_is_dropped_when_a_pass_is_short_of_memory(self):
        stage = _Stage()
        stage.step([stage.req])
        stage.load_ahead.land()
        stage.poll()
        stage.step([stage.req], blocked=True)
        self.assertEqual(stage.load_ahead.num_pins, 0)
        self.assertEqual(stage.load_ahead.num_blocked, 1)
        stage.evict_everything()
        self.assertTrue(stage.cache.tree_core.is_full_device_evicted(stage.host_node))

    def test_a_cache_reset_takes_the_pins_with_the_tree(self):
        stage = _Stage()
        stage.step([stage.req])
        stage.load_ahead.land()
        stage.poll()
        self.assertEqual(stage.load_ahead.num_pins, 1)
        stage.cache.reset()
        # No unlock of a node that no longer exists, and nothing to load.
        self.assertEqual(stage.step([stage.req]), 0)
        self.assertEqual(stage.load_ahead.num_pins, 0)
        self.assertEqual(stage.load_ahead.num_resets, 1)
        self.assertEqual(stage.load_ahead.num_left_queue, 0)

    def test_at_most_one_batch_of_pins(self):
        stage = _Stage()
        second_tokens = _seq(2)
        _to_host(stage.cache, stage.controller, stage.leaves[0])
        second = _req(second_tokens + [7], rid="second")
        self.assertEqual(stage.step([stage.req, second], formed=1), 1)
        stage.load_ahead.land()
        stage.poll()
        # The first is still queued and pinned: no room for a second pin.
        self.assertEqual(stage.step([stage.req, second], formed=1), 0)
        self.assertEqual(stage.load_ahead.num_pins, 1)
        # It left: the next request is loaded.
        self.assertEqual(stage.step([second], formed=1), 1)
        self.assertEqual(stage.load_ahead.pinned_node_ids, (stage.leaves[0],))

    def test_a_load_that_finds_no_room_is_declined_and_leaves_no_pin(self):
        stage = _Stage(device_leaves=4)  # the pool is full
        locks = [
            stage.cache.inc_lock_ref(n).to_dec_params() for n in stage.leaves
        ]  # nothing can be evicted
        available = stage.allocator.available_size()
        self.assertEqual(stage.step([stage.req]), 0)
        self.assertEqual(stage.load_ahead.num_declined, 1)
        self.assertEqual(stage.load_ahead.num_pins, 0)
        self.assertEqual(stage.controller.ack_load_queue, [])
        self.assertEqual(stage.allocator.available_size(), available)
        self.assertTrue(stage.cache.tree_core.is_full_device_evicted(stage.host_node))
        for node_id, params in zip(stage.leaves, locks):
            stage.cache.dec_lock_ref(node_id, params)
        stage.cache.sanity_check()


class TestSameVictimsAsEager(CustomTestCase):
    """The room a load-ahead makes is the eager load's: the same call, the same
    demand, the same victims; the request's new tokens evict at admission."""

    NEW_TOKENS = 6

    def _run(self, *, ahead: bool) -> tuple:
        stage = _Stage(device_leaves=4)  # the pool is full: the load must evict
        cache, allocator = stage.cache, stage.allocator
        if ahead:
            self.assertEqual(stage.step([stage.req]), 1)
            stage.load_ahead.land()
            stage.poll()
            after_load = _evicted(cache, stage.leaves)
            # Admission: the prefix is on device, only the new tokens need room.
            self.assertEqual(
                _match(cache, stage.req.origin_input_ids).host_hit_length, 0
            )
        else:
            # Admission loads the prefix itself (init_load_back's call).
            anchor = _match(cache, stage.req.origin_input_ids).best_match_node
            self.assertTrue(cache.load_back(anchor))
            cache.ready_to_load_host_cache()
            stage.controller.land_loads()
            stage.poll()
            after_load = _evicted(cache, stage.leaves)
        lock = cache.inc_lock_ref(stage.host_node).to_dec_params()
        cache.evict(EvictParams(num_tokens=self.NEW_TOKENS))
        stage.poll()
        cache.dec_lock_ref(stage.host_node, lock)
        return (
            after_load,
            _evicted(cache, stage.leaves),
            cache.tree_core.is_full_device_evicted(stage.host_node),
            allocator.available_size(),
            stage.controller.host.used,
        )

    def test_same_victims_same_pool(self):
        eager = self._run(ahead=False)
        ahead = self._run(ahead=True)
        self.assertEqual(ahead, eager)
        # The load took exactly one leaf, the least recently used.
        self.assertEqual(eager[0], (True, False, False, False))


class TestSibling(CustomTestCase):
    def test_a_sibling_reads_the_prefix_only_after_it_landed(self):
        stage = _Stage()
        cache, controller = stage.cache, stage.controller
        sibling = _req(stage.host_tokens + [9, 9], rid="sibling")

        # Both in reach of the next batch: one load serves both.
        self.assertEqual(stage.step([stage.req, sibling], formed=2), 1)
        self.assertEqual(len(controller.ack_load_queue), 1)
        self.assertEqual(stage.load_ahead.num_pins, 1)
        # Pending in the tree until the ack is reaped: its host copy is pinned.
        node = cache.tree_core.node_by_id(stage.host_node)
        self.assertEqual(node.load_back_pending_id, stage.host_node)
        self.assertIn(stage.host_node, cache.ongoing_load_back)

        # No formation, result or send runs between step and land in the loop, so
        # the first match of the sibling comes after the copy landed here.
        stage.load_ahead.land()
        self.assertTrue(controller.ack_load_queue[0].finish_event.ready)
        match = _match(cache, sibling.origin_input_ids)
        self.assertEqual((match.device_prefix_len, match.host_hit_length), (SEQ, 0))
        self.assertIsNone(host_prefix_anchor(cache, sibling))

        stage.poll()
        self.assertIsNone(node.load_back_pending_id)
        self.assertEqual(cache.ongoing_load_back, {})
        # The sibling stays queued after the first left: the prefix needs no pin
        # of its own beyond the one that goes with the first request.
        self.assertEqual(stage.step([sibling], formed=1), 0)
        cache.sanity_check()


class _Relay:
    """What stage 0 synced last, as the pipeline hands it to the stages after it."""

    def __init__(self):
        self.values = None

    def join(self, cache: UnifiedRadixCache, *, rank: int, size: int) -> None:
        cache.pp_rank, cache.pp_size = rank, size

        def pp_sync(data: torch.Tensor) -> None:
            if rank == 0:
                self.values = data.clone()
            else:
                data.copy_(self.values)

        cache._pp_sync = pp_sync


class TestPipelineStages(CustomTestCase):
    """Every stage loads ahead for its own layers. The copies land at their own
    times; the trees, pools and pins must not part over that."""

    STAGES = 3

    def _stages(self):
        relay = _Relay()
        stages = []
        for rank in range(self.STAGES):
            stage = _Stage(device_leaves=4)
            relay.join(stage.cache, rank=rank, size=self.STAGES)
            stages.append(stage)
        return stages

    @staticmethod
    def _state(stage: _Stage) -> tuple:
        cache = stage.cache
        return (
            _evicted(cache, [stage.host_node, *stage.leaves]),
            # By place: node ids come from one counter for the whole process.
            tuple(
                place
                for place, n in enumerate([stage.host_node, *stage.leaves])
                if n in stage.load_ahead.pinned_node_ids
            ),
            len(cache.ongoing_load_back),
            len(stage.controller.ack_load_queue),
            stage.allocator.available_size(),
            cache.full_evictable_size(),
            stage.controller.host.used,
            stage.load_ahead.num_loads,
        )

    def _assert_in_step(self, stages) -> tuple:
        states = [self._state(stage) for stage in stages]
        for state in states[1:]:
            self.assertEqual(state, states[0])
        return states[0]

    @staticmethod
    def _poll(stages) -> None:
        # Stage 0 first: the stages after it act on what it counted.
        for stage in stages:
            stage.poll()

    def test_stages_take_the_same_decisions_whenever_their_copies_land(self):
        stages = self._stages()
        self._assert_in_step(stages)

        # Iteration i: every stage issues the load for its own queue (same
        # requests, its own objects) at the same point.
        for stage in stages:
            self.assertEqual(stage.step([stage.req]), 1)
        issued = self._assert_in_step(stages)
        self.assertEqual(issued[0][0], False)  # the prefix is in every tree

        # Only the last stage's copy has landed when the polls run: stage 0
        # counts no ack, so no stage reaps one.
        stages[-1].controller.land_loads()
        self._poll(stages)
        self.assertEqual(self._assert_in_step(stages), issued)

        # Each stage lands its own copy before its result point; stage 0's ack
        # is then counted and every stage reaps it in the same poll.
        for stage in stages:
            stage.load_ahead.land()
        self._poll(stages)
        reaped = self._assert_in_step(stages)
        self.assertEqual((reaped[2], reaped[3]), (0, 0))
        self.assertEqual(reaped[1], (0,))

        # Iteration i+1: the request was admitted on every stage.
        for stage in stages:
            self.assertEqual(stage.step([]), 0)
        released = self._assert_in_step(stages)
        self.assertEqual(released[1], ())
        for stage in stages:
            stage.cache.sanity_check()

    def test_a_later_stage_reaps_an_ack_its_copy_has_not_landed_for(self):
        stages = self._stages()
        for stage in stages:
            stage.step([stage.req])
        # Without land(): stage 0's copy is done, the others' are not. The
        # cache's own loading_check blocks on them, as it does for eager loads.
        stages[0].controller.land_loads()
        self._poll(stages)
        state = self._assert_in_step(stages)
        self.assertEqual((state[2], state[3]), (0, 0))
        for stage in stages[1:]:
            self.assertEqual(len(stage.controller.load_waits), 1)


class TestAttach(CustomTestCase):
    def _scheduler(self, *, buffered: bool, cache):
        return SimpleNamespace(
            _pp_hands_off_after_launch=lambda: buffered,
            tree_cache=cache,
            pp_loop_size=8,
        )

    def test_only_the_buffered_hand_off_gets_one(self):
        cache, _, _ = _build()
        self.assertIsNone(SchedulerPPMixin.pp_load_ahead)
        self.assertIsNone(
            attach_pp_load_ahead(self._scheduler(buffered=False, cache=cache))
        )
        load_ahead = attach_pp_load_ahead(self._scheduler(buffered=True, cache=cache))
        self.assertIsInstance(load_ahead, PPLoadAhead)
        self.assertEqual(load_ahead.turn, 8)

    def test_a_cache_it_cannot_serve_gets_none(self):
        empty = SimpleNamespace(_pp_hands_off_after_launch=lambda: True)
        self.assertIsNone(attach_pp_load_ahead(empty))
        cache, _, controller = _build()
        self.assertIsNone(load_ahead_unsupported_reason(cache))
        self.assertIsNotNone(load_ahead_unsupported_reason(object()))
        cache.cache_controller = object()
        self.assertIn("TPU DMA", load_ahead_unsupported_reason(cache))
        cache.cache_controller = controller
        cache.buffer_pipeline = object()
        self.assertIn("buffer-mode", load_ahead_unsupported_reason(cache))
        self.assertIsNone(
            attach_pp_load_ahead(self._scheduler(buffered=True, cache=cache))
        )
        cache.buffer_pipeline = None
        cache.linker = object()
        self.assertIn("linker", load_ahead_unsupported_reason(cache))


class _Recorder:
    def __init__(self):
        self.calls = []

    def step(self, waiting_queue, **flags):
        self.calls.append((list(waiting_queue), flags))


class TestLoopHook(CustomTestCase):
    """What the PP P/D prefill loop tells the load-ahead about its iteration."""

    def _scheduler(self, *, full=False, short=False, load_ahead=None):
        return SimpleNamespace(
            pp_load_ahead=load_ahead,
            last_pass_short_of_memory=short,
            waiting_queue=["q0", "q1"],
            running_batch=SimpleNamespace(batch_is_full=full),
        )

    def _flags(self, scheduler, cur_batch, result_wait=True) -> dict:
        SchedulerPPMixin._pp_load_ahead_step(scheduler, cur_batch, result_wait)
        return scheduler.pp_load_ahead.calls[-1][1]

    def test_without_a_load_ahead_the_hook_does_nothing(self):
        scheduler = self._scheduler(load_ahead=None)
        SchedulerPPMixin._pp_load_ahead_step(scheduler, None, True)

    def test_flags(self):
        batch = SimpleNamespace(reqs=["a", "b", "c"])
        scheduler = self._scheduler(load_ahead=_Recorder())
        self.assertEqual(
            self._flags(scheduler, batch),
            {"formed": 3, "blocked": False, "result_wait": True},
        )
        self.assertEqual(scheduler.pp_load_ahead.calls[-1][0], ["q0", "q1"])
        # Nothing formed (the running cap): the wait a load should use.
        full = self._scheduler(full=True, load_ahead=_Recorder())
        self.assertEqual(
            self._flags(full, None, result_wait=False),
            {"formed": 0, "blocked": False, "result_wait": False},
        )
        # A batch formed and the pass then reached the running cap: no shortage.
        self.assertFalse(self._flags(full, batch)["blocked"])
        # A request refused for memory or the continuing chunk parked, with or
        # without a batch.
        short = self._scheduler(short=True, load_ahead=_Recorder())
        self.assertTrue(self._flags(short, batch)["blocked"])
        self.assertTrue(self._flags(short, None)["blocked"])

    def test_the_pass_reports_only_memory(self):
        """The scheduler's flag follows its own memory verdict: cleared at the
        start of a pass, set where a request is refused for memory or the
        continuing chunk is parked, and not where the running cap stops it."""
        import inspect

        from sglang.srt.managers.scheduler import Scheduler

        source = inspect.getsource(Scheduler._get_new_batch_prefill_raw)
        flag = "self.last_pass_short_of_memory"
        self.assertEqual(source.count(flag), 3)
        self.assertLess(source.index(flag + " = False"), source.index("return "))
        refused = source.index("res == AddReqResult.NO_TOKEN")
        self.assertIn(flag + " = True", source[refused : refused + 400])

    def test_the_loop_lands_between_the_result_wait_and_the_result(self):
        import inspect

        source = inspect.getsource(SchedulerPPMixin.event_loop_pp_disagg_prefill)
        step = source.index("self._pp_load_ahead_step(")
        wait = source.index("d2h_event.synchronize()", step)
        land = source.index("self.pp_load_ahead.land()", wait)
        result = source.index("self._pp_process_batch_result(", land)
        launch = source.index("self._pp_launch_batch(")
        self.assertLess(launch, step)
        self.assertLess(land, result)
        # Nothing but the result wait runs between the issue and the land.
        between = source[step:land]
        self.assertNotIn("get_new_batch_prefill", between)
        self.assertNotIn("process_", between)
        self.assertNotIn("_pp_pd_send", between)
        # The other PP loops have no hook.
        for name in ("event_loop_pp", "event_loop_pp_disagg_decode"):
            loop = getattr(SchedulerPPMixin, name, None)
            if loop is not None:
                self.assertNotIn("pp_load_ahead", inspect.getsource(loop))


class TestModuleSurface(CustomTestCase):
    def test_no_switch_and_no_size(self):
        import inspect

        source = inspect.getsource(load_ahead_module)
        self.assertNotIn("tpu_envs", source)
        self.assertNotIn("os.environ", source)


if __name__ == "__main__":
    unittest.main()
