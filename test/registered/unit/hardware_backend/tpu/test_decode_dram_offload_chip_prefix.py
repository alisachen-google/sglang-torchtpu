"""The decode of a pipeline-parallel prefill keeps the prompts it served in its
radix cache, on its chips only, with the offload to decode DRAM on.

What must hold: a later turn finds its prefix there and receives the rest; the
kept pages are the ones the turn before filled, untouched; a prefix a request
is using is never taken; and the decode's host pool, the prefill's extension,
is neither written nor evicted for a kept prefix. Behind a tensor-parallel
prefill, whose pushed sessions are in the decode's radix cache, the decode
still frees a finished request's KV."""

import random
import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from sglang.srt.managers.schedule_batch import ReqKvInfo
from sglang.srt.mem_cache.base_prefix_cache import (
    EvictParams,
    InsertParams,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.common import release_kv_cache
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

from sglang_tpu.disaggregation.decode_dram_offload import (
    dram_offload_hooks,
    radix_host_ops,
    stage_pool_builder,
)
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.testing.decode_dram_offload import (
    HYBRID_PAGE,
    device_hit,
    full_cache,
    host_hit,
    hybrid_cache,
    insert_tokens,
)

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

FULL = radix_host_ops._FULL


def decode_cache(*, serves_from_chips, kv_size=64, host_capacity=64):
    """A real write-back tree over CPU pools, as a decode's with the offload
    on: behind a pipeline prefill (``serves_from_chips``) or a tensor-parallel
    one."""
    cache, allocator = full_cache(kv_size=kv_size, host_capacity=host_capacity)
    cache.cache_controller.decode_dram_extension = (
        dram_offload_hooks.DecodeDramOffloadExtension(
            landing=None, source=None, serves_from_chips=serves_from_chips
        )
    )
    return cache, allocator


def hooked_eviction():
    """The cache's eviction step as the installed offload wraps it."""
    upstream = UnifiedRadixCache._evict_device_leaf

    def wrapper(cache, node_id, tracker):
        return dram_offload_hooks._evict_device_leaf(upstream, cache, node_id, tracker)

    return patch.object(UnifiedRadixCache, "_evict_device_leaf", wrapper)


def host_is_untouched(cache) -> bool:
    controller = cache.cache_controller
    return (
        controller.host.used == 0
        and not controller.write_queue
        and not controller.ack_write_queue
        and not cache.ongoing_write_through
    )


def tree_nodes(cache):
    nodes, stack = [], list(cache.tree_core.root_node.children.values())
    while stack:
        node = stack.pop()
        nodes.append(node)
        stack.extend(node.children.values())
    return nodes


class _Request:
    """A decode request as the cache's checkpoint and release read it."""

    rid = "turn"
    extra_key = None
    cache_salt = None
    priority = 0
    kv_rotation_base = None
    session = None
    session_id = None
    swa_branching_seqlen = None

    def __init__(self, tokens, *, row, protected_len, lock):
        self.full_untruncated_fill_ids = array("q", tokens)
        self.origin_input_ids = array("q", tokens)
        self.output_ids = array("q")
        self.extend_end = len(tokens)
        self.prefix_len = protected_len
        self.lock = lock
        self.last_node = lock.node
        self.skip_radix_cache_insert = False
        self.finished_reason = None
        self.kv = ReqKvInfo(
            req_pool_idx=row,
            kv_committed_len=len(tokens),
            kv_allocated_len=len(tokens),
            cache_protected_len=protected_len,
        )

    def get_fill_ids(self):
        return self.full_untruncated_fill_ids

    def refresh_fill_ids(self):
        pass

    def finished(self):
        return self.finished_reason is not None

    def owned_kv_len(self):
        return self.kv.kv_committed_len


class _Decode:
    """The steps of a decode request on the cache: match and lock its prefix
    (pre-allocation), receive the pages after it, finish. The KV of a token is
    its id written into its page, by whoever computed it."""

    def __init__(self, test, *, serves_from_chips, kv_size=64):
        self.test = test
        self.cache, self.allocator = decode_cache(
            serves_from_chips=serves_from_chips, kv_size=kv_size
        )
        self.pool = self.cache.req_to_token_pool
        # One value a page, in place of the pool's tensors.
        self.kv = torch.zeros(kv_size + 1, dtype=torch.int64)
        self.queue = SimpleNamespace(tree_cache=self.cache)
        self.kv_size = kv_size

    def admit(self, tokens):
        """Pre-allocation; None when the pool cannot take the request."""
        match = self.cache.match_prefix(
            MatchPrefixParams(key=RadixKey(array("q", tokens)))
        )
        held = match.device_prefix_len
        self.test.assertEqual(match.host_hit_length, 0)
        lock = self.cache.lock(match.last_device_node)
        need = len(tokens) - held
        if self.allocator.available_size() < need:
            with hooked_eviction():
                self.cache.evict(
                    EvictParams(num_tokens=need - self.allocator.available_size())
                )
        received = self.allocator.alloc(need) if need else torch.empty(0, dtype=int)
        if received is None:
            self.cache.unlock(lock)
            return None
        (row,) = self.pool.alloc_rows(1)
        kept = self.cache.path_device_indices(match.last_device_node)[:held]
        indices = torch.cat([kept, received]).to(torch.int64)
        self.pool.write((row, slice(0, len(tokens))), indices)
        # What the prefill sends, and the decode then computes, lands in the
        # received pages only.
        self.kv[received] = torch.tensor(tokens[held:], dtype=torch.int64)
        req = _Request(tokens, row=row, protected_len=held, lock=lock)
        upstream = MagicMock()
        dram_offload_hooks._decode_add(upstream, self.queue, req)
        upstream.assert_called_once_with(self.queue, req)
        return SimpleNamespace(req=req, held=held, received=received, tokens=tokens)

    def kv_of(self, turn):
        row = turn.req.kv.req_pool_idx
        indices = self.pool.req_to_token[row, : len(turn.tokens)]
        return self.kv[indices].tolist()

    def finish(self, turn, *, aborted=False):
        turn.req.finished_reason = "abort" if aborted else "stop"
        release_kv_cache(turn.req, self.cache, checkpoint=not aborted)

    def pages_accounted(self, running=()):
        """Every page is free, in the tree, or a running request's own."""
        in_tree = sum(
            len(node.component_data[FULL].value) for node in tree_nodes(self.cache)
        )
        own = sum(len(turn.tokens) - turn.held for turn in running)
        return self.allocator.available_size() + in_tree + own == self.kv_size


class TestDecodeKeepsWhatItServed(CustomTestCase):
    def test_next_turn_finds_its_prefix_on_the_chips_and_receives_the_rest(self):
        decode = _Decode(self, serves_from_chips=True)
        first = list(range(100, 116))
        turn = decode.admit(first)
        self.assertEqual(turn.held, 0)
        self.assertFalse(turn.req.skip_radix_cache_insert)
        decode.finish(turn)
        self.assertEqual(decode.cache.evictable_size(), 16)
        self.assertEqual(decode.allocator.available_size(), 48)

        second = first + list(range(300, 308))
        turn = decode.admit(second)
        self.assertEqual(turn.held, 16)
        self.assertEqual(len(turn.received), 8)
        # The kept pages hold what the first turn put there.
        self.assertEqual(decode.kv_of(turn), second)
        # In use by a request, the prefix is not evictable.
        self.assertEqual(decode.cache.evictable_size(), 0)
        with hooked_eviction():
            decode.cache.evict(EvictParams(num_tokens=64))
        self.assertEqual(device_hit(decode.cache, first), 16)
        self.assertEqual(decode.kv_of(turn), second)
        decode.finish(turn)
        self.assertEqual(decode.cache.evictable_size(), 24)
        self.assertTrue(decode.pages_accounted())
        self.assertTrue(host_is_untouched(decode.cache))

    def test_an_aborted_request_releases_the_prefix_and_keeps_nothing_new(self):
        decode = _Decode(self, serves_from_chips=True)
        first = list(range(100, 116))
        decode.finish(decode.admit(first))
        turn = decode.admit(first + list(range(300, 308)))
        self.assertEqual(decode.cache.evictable_size(), 0)
        decode.finish(turn, aborted=True)
        # The prefix is whole and evictable again; the aborted tail is freed.
        self.assertEqual(device_hit(decode.cache, turn.tokens), 16)
        self.assertEqual(decode.cache.evictable_size(), 16)
        self.assertEqual(decode.allocator.available_size(), 48)
        for node in tree_nodes(decode.cache):
            self.assertEqual(node.component_data[FULL].lock_ref, 0)
        self.assertTrue(host_is_untouched(decode.cache))

    def test_behind_a_tensor_parallel_prefill_a_finished_request_is_freed(self):
        # Its pushed sessions are in this cache: nothing of the decode's own
        # joins them.
        decode = _Decode(self, serves_from_chips=False)
        first = list(range(100, 116))
        turn = decode.admit(first)
        self.assertTrue(turn.req.skip_radix_cache_insert)
        decode.finish(turn)
        self.assertEqual(device_hit(decode.cache, first), 0)
        self.assertEqual(decode.allocator.available_size(), 64)
        self.assertEqual(decode.admit(first + [300]).held, 0)

    def test_a_request_core_bars_from_the_tree_stays_barred(self):
        for serves_from_chips in (True, False):
            with self.subTest(serves_from_chips=serves_from_chips):
                cache, _ = decode_cache(serves_from_chips=serves_from_chips)
                req = SimpleNamespace(skip_radix_cache_insert=True)
                upstream = MagicMock(return_value="added")
                queue = SimpleNamespace(tree_cache=cache)
                self.assertEqual(
                    dram_offload_hooks._decode_add(upstream, queue, req, 1, key=2),
                    "added",
                )
                self.assertTrue(req.skip_radix_cache_insert)
                upstream.assert_called_once_with(queue, req, 1, key=2)

    def test_a_cache_without_the_decode_extension_frees_as_before(self):
        cache, _ = full_cache()
        for extension in (None, SimpleNamespace()):
            cache.cache_controller.decode_dram_extension = extension
            req = SimpleNamespace(skip_radix_cache_insert=False)
            dram_offload_hooks._decode_add(
                MagicMock(), SimpleNamespace(tree_cache=cache), req
            )
            self.assertTrue(req.skip_radix_cache_insert)


class TestWaitingPromptRecency(CustomTestCase):
    """A queued turn can refresh a FULL path, but never reserve its pages."""

    def enqueue(
        self,
        cache,
        tokens,
        *,
        backlog=1,
        rebootstrap=False,
        tail=8,
        salt=None,
        extra=None,
        mark=True,
        skip=False,
    ):
        from sglang_tpu import pd_decode_swa_hicache as swa

        req = SimpleNamespace(
            origin_input_ids=array("q", tokens),
            output_ids=array("q"),
            extra_key=extra,
            cache_salt=salt,
            skip_radix_cache_insert=skip,
            bootstrap_room=19,
        )
        waiting = SimpleNamespace(req=req, is_rebootstrap=rebootstrap)
        queue = SimpleNamespace(
            queue=[object() for _ in range(backlog)],
            tree_cache=cache,
            _uses_swa_tail_prealloc=lambda: True,
            _window_tails=lambda length: {"window": min(tail, length)},
        )

        def upstream(q, r, is_rebootstrap):
            self.assertIs(q, queue)
            self.assertIs(r, req)
            self.assertEqual(is_rebootstrap, rebootstrap)
            q.queue.append(waiting)
            return waiting

        with patch.object(swa, "uses_full_only_host_cache", return_value=mark):
            result = dram_offload_hooks._create_receiver_and_enqueue(
                upstream, queue, req, is_rebootstrap=rebootstrap
            )
        self.assertIs(result, waiting)
        self.assertEqual(len(queue.queue), backlog + 1)

    def test_refresh_changes_victim_without_pinning_or_copying(self):
        decode = _Decode(self, serves_from_chips=True)
        first, second = list(range(100, 116)), list(range(200, 216))
        for ids in (first, second):
            decode.finish(decode.admit(ids))
        cache = decode.cache
        before = decode.kv.clone()
        self.enqueue(cache, first + list(range(300, 308)))
        self.assertEqual(cache.evictable_size(), 32)
        self.assertEqual(decode.allocator.available_size(), 32)
        self.assertTrue(torch.equal(before, decode.kv))
        self.assertTrue(host_is_untouched(cache))
        with hooked_eviction():
            result = cache.evict(EvictParams(num_tokens=16))
        self.assertEqual(result.num_tokens_evicted, 16)
        self.assertEqual(device_hit(cache, second), 0)
        turn = decode.admit(first + list(range(300, 308)))
        self.assertEqual(turn.held, 16)
        self.assertEqual(len(turn.received), 8)
        decode.finish(turn)
        with hooked_eviction():
            self.assertEqual(
                cache.evict(EvictParams(num_tokens=24)).num_tokens_evicted, 24
            )
        self.assertEqual(decode.allocator.available_size(), 64)
        self.assertTrue(host_is_untouched(cache))

    def test_does_not_split_or_retain_unmatched_pages(self):
        cache, allocator = decode_cache(serves_from_chips=True)
        ids = list(range(100, 132))
        insert_tokens(cache, allocator, ids)
        (node,) = tree_nodes(cache)
        before = node.last_access_time
        self.enqueue(cache, ids[:16] + list(range(200, 216)))
        self.assertGreater(node.last_access_time, before)
        self.assertEqual(tree_nodes(cache), [node])
        self.assertEqual(cache.evictable_size(), 32)
        self.assertTrue(host_is_untouched(cache))

    def test_ignores_empty_or_unrelated_lookups(self):
        cache, allocator = decode_cache(serves_from_chips=True)
        ids = list(range(100, 116))
        insert_tokens(cache, allocator, ids)
        (node,) = tree_nodes(cache)
        for opts in (
            {"backlog": 0},
            {"rebootstrap": True},
            {"tail": 32},
            {"extra": "other"},
            {"salt": "other"},
            {"mark": False},
            {"skip": True},
        ):
            with self.subTest(opts=opts):
                before = node.last_access_time
                self.enqueue(cache, ids + list(range(300, 308)), **opts)
                self.assertEqual(node.last_access_time, before)
        self.assertEqual(cache.evictable_size(), 16)

    def test_foreign_cache_or_no_trace_receiver_still_enqueues(self):
        ids = list(range(100, 116))
        self.enqueue(object(), ids)
        cache, allocator = decode_cache(serves_from_chips=True)
        insert_tokens(cache, allocator, ids)
        with tpu_envs.SGLANG_PD_OFFLOAD_TRACE.override(True):
            self.enqueue(cache, ids + list(range(300, 308)))
        self.assertEqual(cache.evictable_size(), len(ids))
        self.assertTrue(host_is_untouched(cache))

    def test_ignores_forced_miss_other_tree_and_reprefill_tail(self):
        cache, allocator = decode_cache(serves_from_chips=True)
        ids = list(range(100, 116))
        insert_tokens(cache, allocator, ids)
        (node,) = tree_nodes(cache)
        before = node.last_access_time
        with dram_offload_hooks.srt_envs.SGLANG_RADIX_FORCE_MISS.override(True):
            self.enqueue(cache, ids + list(range(300, 308)))
        with patch.object(cache.tree_core, "touch_full_device_prefix", None):
            self.enqueue(cache, ids + list(range(300, 308)))
        with patch.object(cache, "window_reprefill_tail_tokens", return_value=16):
            self.enqueue(cache, ids + list(range(300, 308)), tail=8)
        self.assertEqual(node.last_access_time, before)

    def test_full_walk_counts_partial_pages_and_pins_whole_nodes(self):
        for eagle in (False, True):
            cache, _ = decode_cache(serves_from_chips=True)
            core = cache.tree_core
            core.is_eagle = eagle
            core.page_size = 4
            ids = array("q", range(100, 133))
            for stop in (8, 20, 32):
                cache.insert(
                    InsertParams(
                        key=RadixKey(ids[: stop + eagle]),
                        value=torch.arange(stop + eagle),
                    )
                )
            nodes = tree_nodes(cache)
            self.assertEqual(len(nodes), 3)
            for limit in range(34):
                key = RadixKey(ids, limit=limit)
                before = [node.last_access_time for node in nodes]
                matched, node_id, pinned = core.match_full_device_prefix(key)
                expected = max(0, limit - eagle) // 4 * 4
                depth = next(
                    i for i, length in enumerate((0, 8, 20, 32)) if expected <= length
                )
                self.assertEqual((matched, pinned), (expected, (0, 8, 20, 32)[depth]))
                self.assertEqual(node_id, [core.root_node, *nodes][depth].id)
                self.assertEqual([node.last_access_time for node in nodes], before)
            for offset in range(33):
                other = ids[:]
                other[offset] += 1
                hit = core.touch_full_device_prefix(RadixKey(other))
                self.assertEqual(hit, max(0, offset - eagle) // 4 * 4)
            self.assertEqual(tree_nodes(cache), nodes)

    def test_does_not_change_a_shared_host_tree(self):
        cache, allocator = decode_cache(serves_from_chips=False)
        ids = list(range(100, 116))
        insert_tokens(cache, allocator, ids)
        (node,) = tree_nodes(cache)
        before = node.last_access_time
        self.enqueue(cache, ids + list(range(300, 308)))
        self.assertEqual(node.last_access_time, before)

    def test_hint_is_advisory_under_pressure(self):
        decode = _Decode(self, serves_from_chips=True)
        ids = list(range(100, 116))
        decode.finish(decode.admit(ids))
        self.enqueue(decode.cache, ids + list(range(300, 308)))
        with hooked_eviction():
            self.assertEqual(
                decode.cache.evict(EvictParams(num_tokens=16)).num_tokens_evicted, 16
            )
        turn = decode.admit(ids + list(range(300, 308)))
        self.assertEqual(turn.held, 0)
        self.assertEqual(len(turn.received), 24)
        decode.finish(turn)
        self.assertTrue(host_is_untouched(decode.cache))

    def test_active_branch_stays_locked(self):
        decode = _Decode(self, serves_from_chips=True)
        first, second = list(range(100, 116)), list(range(200, 216))
        decode.finish(decode.admit(first))
        active = decode.admit(first + list(range(300, 308)))
        decode.finish(decode.admit(second))
        before = decode.kv.clone()
        self.enqueue(decode.cache, second + list(range(400, 408)))
        with hooked_eviction():
            result = decode.cache.evict(EvictParams(num_tokens=32))
        self.assertEqual(result.num_tokens_evicted, 16)
        self.assertEqual(device_hit(decode.cache, first), 16)
        self.assertEqual(device_hit(decode.cache, second), 0)
        self.assertTrue(torch.equal(before, decode.kv))
        decode.finish(active)
        self.assertTrue(host_is_untouched(decode.cache))

    def test_trace_counts_only_complete_pages_before_the_window(self):
        cache, _ = hybrid_cache(window=128)
        tracer = MagicMock()
        cache.cache_controller.decode_dram_extension = (
            dram_offload_hooks.DecodeDramOffloadExtension(
                landing=SimpleNamespace(tracer=tracer),
                source=None,
                serves_from_chips=True,
            )
        )
        ids = list(range(5 * HYBRID_PAGE))
        cache.insert(
            InsertParams(key=RadixKey(array("q", ids)), value=torch.arange(len(ids)))
        )
        nodes = tree_nodes(cache)
        swabytes = [
            node.component_data[ComponentType.SWA].value.clone() for node in nodes
        ]
        self.assertEqual(sum(map(len, swabytes)), len(ids))
        with tpu_envs.SGLANG_PD_OFFLOAD_TRACE.override(True):
            self.enqueue(cache, ids, tail=HYBRID_PAGE + 1)
        tracer.emit.assert_called_once_with(
            "decode_prefix_touch", room=19, matched=3 * HYBRID_PAGE
        )
        self.assertEqual(tree_nodes(cache), nodes)
        for node, before in zip(nodes, swabytes, strict=True):
            self.assertTrue(
                torch.equal(node.component_data[ComponentType.SWA].value, before)
            )
        self.assertTrue(host_is_untouched(cache))

    def test_bigram_counts_the_boundary_token_once(self):
        cache, allocator = decode_cache(serves_from_chips=True)
        cache.tree_core.is_eagle = True
        ids = list(range(100, 117))
        insert_tokens(cache, allocator, ids)
        with patch.object(
            cache.tree_core,
            "touch_full_device_prefix",
            wraps=cache.tree_core.touch_full_device_prefix,
        ) as touch:
            self.enqueue(cache, ids, tail=8)
        (key,) = touch.call_args.args
        self.assertEqual(key.limit, 10)
        self.assertEqual(cache.tree_core.match_full_device_prefix(key)[0], 9)


class TestQueuedFullEviction(CustomTestCase):
    """Exercise the ownership list and real CPU FULL tree together."""

    def setUp(self):
        super().setUp()
        from sglang.srt.managers.scheduler_components.request_list import (
            IndexedReqList,
            ListKind,
            move,
        )

        self.move = move
        self.cache, self.allocator = decode_cache(serves_from_chips=True)
        self.full = self.cache.tree_core.components_by_type[ComponentType.FULL]
        self.wait = IndexedReqList(ListKind.PD_PREALLOC, req_of=lambda entry: entry.req)
        self.next = IndexedReqList(ListKind.PD_RETRACTED)
        self.a = list(range(100, 116))
        self.b = list(range(200, 216))
        self.tail = list(range(300, 308))
        self.move([SimpleNamespace(req=SimpleNamespace(owner_list=None))], self.wait)

    def put(self, ids):
        insert_tokens(self.cache, self.allocator, ids)

    def queue(self, ids, *, rebootstrap=False):
        from sglang_tpu import pd_decode_swa_hicache as swa

        req = SimpleNamespace(
            origin_input_ids=array("q", ids + self.tail),
            output_ids=array("q"),
            extra_key=None,
            cache_salt=None,
            skip_radix_cache_insert=False,
            owner_list=None,
            bootstrap_room=55,
        )
        q = SimpleNamespace(
            queue=self.wait,
            tree_cache=self.cache,
            _window_tails=lambda n: {"window": len(self.tail)},
        )

        def submit(queue, request):
            receiver = SimpleNamespace(req=request, is_rebootstrap=rebootstrap)
            self.move([receiver], queue.queue)
            return receiver

        with patch.object(swa, "uses_full_only_host_cache", return_value=True):
            return dram_offload_hooks._create_receiver_and_enqueue(submit, q, req)

    def evict(self, n):
        with hooked_eviction():
            self.assertEqual(
                self.cache.evict(EvictParams(num_tokens=n)).num_tokens_evicted, n
            )
        self.assertIsNone(self.full._device_walk_key)
        self.assertTrue(host_is_untouched(self.cache))

    def test_queue_moves_the_victim_but_all_pages_stay_reclaimable(self):
        self.put(self.a)
        waiting = self.queue(self.a)
        self.put(self.b)
        self.assertTrue(waiting._pd_waiting_full_ids)
        self.assertEqual(self.cache.evictable_size(), 32)
        self.evict(16)
        self.assertEqual(device_hit(self.cache, self.b), 0)
        self.assertEqual(device_hit(self.cache, self.a), 16)
        self.evict(16)
        self.assertEqual(self.allocator.available_size(), 64)
        # Stale ids left on an older receiver cannot match a replacement node.
        self.put(self.a)
        self.put(self.b)
        self.evict(16)
        self.assertEqual(device_hit(self.cache, self.a), 0)

    def test_trace_reports_whether_pending_data_is_evictable(self):
        tracer = MagicMock()
        self.cache.cache_controller.decode_dram_extension = (
            dram_offload_hooks.DecodeDramOffloadExtension(
                landing=SimpleNamespace(tracer=tracer),
                source=None,
                serves_from_chips=True,
            )
        )
        self.put(self.a)
        self.queue(self.a)
        self.put(self.b)
        with tpu_envs.SGLANG_PD_OFFLOAD_TRACE.override(True):
            self.evict(16)
        tracer.emit.assert_called_once_with(
            "decode_prefix_order", waiting=2, nodes=1, candidates=1, leaves=2
        )

    def test_last_receiver_leaving_ends_deferral_before_the_next_walk(self):
        self.put(self.a)
        first = self.queue(self.a)
        second = self.queue(self.a)
        self.move([first.req], self.next)
        self.assertEqual(
            self.full.device_eviction_hints(), set(second._pd_waiting_full_ids)
        )
        self.move([second.req], self.next)
        self.put(self.b)
        self.evict(16)
        self.assertEqual(device_hit(self.cache, self.a), 0)
        self.assertEqual(device_hit(self.cache, self.b), 16)

    def test_partial_last_node_does_not_promote_unmatched_suffix(self):
        self.put(self.a)
        self.put(self.a + self.b)
        entry = self.queue(self.a + self.b[:4])
        head, tail = tree_nodes(self.cache)
        self.assertEqual(entry._pd_waiting_full_ids, (head.id,))
        self.assertNotIn(tail.id, self.full.device_eviction_hints())
        self.put(self.b)
        self.evict(32)
        self.assertEqual(device_hit(self.cache, self.a + self.b), 16)
        self.assertEqual(device_hit(self.cache, self.b), 0)
        self.evict(16)

    def test_no_deferral_for_miss_partial_only_or_rebootstrap(self):
        self.put(self.a)
        for e in (
            self.queue(self.b),
            self.queue(self.a[:8]),
            self.queue(self.a, rebootstrap=True),
        ):
            self.assertFalse(hasattr(e, "_pd_waiting_full_ids"))
        self.assertIsNone(self.full.device_eviction_hints)

    def test_live_lock_wins_even_if_only_other_leaf_is_waiting(self):
        self.put(self.a)
        self.queue(self.a)
        self.put(self.b)
        other = self.cache.tree_core.match_full_device_prefix(
            RadixKey(array("q", self.b))
        )[1]
        lock = self.cache.lock(other)
        try:
            self.evict(16)
            self.assertEqual(device_hit(self.cache, self.a), 0)
            self.assertEqual(device_hit(self.cache, self.b), 16)
        finally:
            self.cache.unlock(lock)

    def test_queue_snapshot_has_no_ownership_and_respects_explicit_policy(self):
        import gc
        import weakref

        from sglang.srt.mem_cache.evict_policy import FIFOStrategy

        self.put(self.a)
        with patch.object(self.cache.tree_core, "eviction_strategy", FIFOStrategy()):
            self.queue(self.a)
            self.assertIsNone(self.full.device_eviction_hints)
        self.queue(self.a)
        ref = weakref.ref(self.wait)
        del self.wait
        gc.collect()
        self.assertIsNone(ref())
        self.assertEqual(self.full.device_eviction_hints(), set())


class TestKeptPrefixIsDroppedNotWrittenBack(CustomTestCase):
    def test_eviction_frees_the_pages_and_leaves_the_host_pool_alone(self):
        cache, allocator = decode_cache(serves_from_chips=True)
        first, second = list(range(100, 116)), list(range(200, 216))
        insert_tokens(cache, allocator, first)
        insert_tokens(cache, allocator, second)
        with hooked_eviction():
            result = cache.evict(EvictParams(num_tokens=16))
        self.assertEqual(result.num_tokens_evicted, 16)
        self.assertEqual(allocator.available_size(), 48)
        # The older one is gone from both tiers, node included.
        self.assertEqual((device_hit(cache, first), host_hit(cache, first)), (0, 0))
        self.assertEqual(device_hit(cache, second), 16)
        self.assertEqual(len(tree_nodes(cache)), 1)
        self.assertTrue(host_is_untouched(cache))

    def test_a_full_host_pool_neither_blocks_the_eviction_nor_loses_a_page(self):
        # The store's pages are not this cache's to evict for room.
        cache, allocator = decode_cache(serves_from_chips=True, host_capacity=8)
        host = cache.cache_controller.host
        stored = host.alloc(8)
        self.assertIsNotNone(stored)
        insert_tokens(cache, allocator, list(range(100, 132)))
        with hooked_eviction(), patch.object(cache, "evict_host") as evict_host:
            result = cache.evict(EvictParams(num_tokens=32))
        self.assertEqual(result.num_tokens_evicted, 32)
        self.assertEqual(allocator.available_size(), 64)
        evict_host.assert_not_called()
        self.assertEqual(host.used, 8)

    def test_a_shared_prefix_outlives_the_branch_evicted_first(self):
        cache, allocator = decode_cache(serves_from_chips=True)
        shared = list(range(100, 108))
        older, newer = shared + [1, 2, 3, 4], shared + [5, 6, 7, 8]
        insert_tokens(cache, allocator, older)
        match = cache.match_prefix(MatchPrefixParams(key=RadixKey(array("q", newer))))
        kept = cache.path_device_indices(match.last_device_node)[:8]
        cache.insert(
            InsertParams(
                key=RadixKey(array("q", newer)),
                value=torch.cat([kept, allocator.alloc(4)]),
                prev_prefix_len=8,
            )
        )
        with hooked_eviction():
            cache.evict(EvictParams(num_tokens=4))
        self.assertEqual(device_hit(cache, older), 8)
        self.assertEqual(device_hit(cache, newer), 12)
        with hooked_eviction():
            cache.evict(EvictParams(num_tokens=12))
        self.assertEqual(device_hit(cache, newer), 0)
        self.assertEqual(tree_nodes(cache), [])
        self.assertEqual(allocator.available_size(), 64)
        self.assertTrue(host_is_untouched(cache))

    def test_the_same_tree_writes_back_without_the_extension(self):
        # What the wrapper replaces: under write_back the victim is copied to
        # the host pool and stays matched there.
        cache, allocator = decode_cache(serves_from_chips=False)
        first = list(range(100, 116))
        insert_tokens(cache, allocator, first)
        with hooked_eviction():
            cache.evict(EvictParams(num_tokens=16))
        self.assertEqual(cache.cache_controller.host.used, 16)
        self.assertEqual(host_hit(cache, first), 16)

    def test_a_leaf_the_walk_already_deleted_is_skipped(self):
        cache, _ = decode_cache(serves_from_chips=True)
        with patch.object(dram_offload_hooks, "drop_device_leaf") as drop:
            self.assertIsNone(
                dram_offload_hooks._evict_device_leaf(MagicMock(), cache, 10**9, {})
            )
        drop.assert_not_called()


class TestSlidingWindowTree(CustomTestCase):
    def test_a_kept_path_and_its_window_are_dropped_together(self):
        # The decode's tree of a sliding-window model: full KV has a host pool,
        # the window none (pd_decode_swa_hicache's full-only stack).
        cache, _ = hybrid_cache(window=128)
        swa = cache.components[ComponentType.SWA]
        swa_host = swa._swa_kv_pool_host
        swa._swa_kv_pool_host = None
        cache.tree_core.has_swa_host_pool = False
        cache.cache_controller.extra_hosts.clear()
        cache.cache_controller.decode_dram_extension = (
            dram_offload_hooks.DecodeDramOffloadExtension(
                landing=None, source=None, serves_from_chips=True
            )
        )
        tokens = list(range(5 * HYBRID_PAGE))
        cache.insert(
            InsertParams(
                key=RadixKey(array("q", tokens)), value=torch.arange(len(tokens))
            )
        )
        self.assertEqual(device_hit(cache, tokens), len(tokens))
        with hooked_eviction():
            result = cache.evict(EvictParams(num_tokens=len(tokens)))
        self.assertEqual(sum(result.window_num_tokens_evicted.values()), len(tokens))
        self.assertEqual(result.num_tokens_evicted, len(tokens))
        self.assertEqual(tree_nodes(cache), [])
        self.assertTrue(host_is_untouched(cache))
        self.assertEqual(swa_host.used, 0)


class TestRandomTurnsOverASmallPool(CustomTestCase):
    """Conversations taking turns on a pool that holds a few of them: running
    requests, finishes and aborts in any order, with evictions in between."""

    def test_kept_prefixes_stay_exact_and_only_unused_ones_are_dropped(self):
        for seed in range(20):
            with self.subTest(seed=seed):
                self._run(random.Random(seed))

    def _run(self, rng):
        decode = _Decode(self, serves_from_chips=True, kv_size=96)
        prompts = {c: [1000 * (c + 1) + n for n in range(8)] for c in range(6)}
        running = {}
        hits = 0
        dropped = []
        drop_device_leaf = dram_offload_hooks.drop_device_leaf

        def counting_drop(cache, node_id, tracker):
            node = cache.tree_core.node_by_id(node_id)
            # Only what no request is using.
            self.assertEqual(node.component_data[FULL].lock_ref, 0)
            dropped.append(len(node.component_data[FULL].value))
            return drop_device_leaf(cache, node_id, tracker)

        patcher = patch.object(dram_offload_hooks, "drop_device_leaf", counting_drop)
        patcher.start()
        self.addCleanup(patcher.stop)
        for step in range(200):
            idle = [c for c in prompts if c not in running]
            if idle and len(running) < 3 and rng.random() < 0.6:
                conversation = rng.choice(idle)
                grown = prompts[conversation] + [
                    10**6 + 1000 * step + n for n in range(rng.randint(1, 6))
                ]
                if len(grown) > 40:
                    grown = grown[:8]
                turn = decode.admit(grown)
                if turn is not None:
                    hits += turn.held > 0
                    running[conversation] = turn
            elif running:
                conversation = rng.choice(sorted(running))
                turn = running.pop(conversation)
                aborted = rng.random() < 0.2
                # Until its end the request read the KV of its own tokens,
                # the kept prefix included.
                self.assertEqual(decode.kv_of(turn), turn.tokens)
                decode.finish(turn, aborted=aborted)
                if not aborted:
                    prompts[conversation] = turn.tokens
            for turn in running.values():
                self.assertEqual(decode.kv_of(turn), turn.tokens)
            self.assertTrue(decode.pages_accounted(running.values()))
            self.assertTrue(host_is_untouched(decode.cache))
        patcher.stop()
        self.assertGreater(hits, 10)
        self.assertGreater(sum(dropped), 96)
        for turn in running.values():
            decode.finish(turn)
        with hooked_eviction():
            decode.cache.evict(EvictParams(num_tokens=96))
        self.assertEqual(decode.allocator.available_size(), 96)
        self.assertEqual(tree_nodes(decode.cache), [])


class TestStageDecodeServesFromChips(CustomTestCase):
    def _attach(self, cache, *, pipeline):
        own = cache.cache_controller.host
        own.transfer = SimpleNamespace(
            num_host_pages=64, _device_tensors=[[SimpleNamespace(device="cpu")]]
        )
        channel = MagicMock()
        channel._mgr = SimpleNamespace(attn_tp_rank=0, attn_tp_size=1, pp_size=1)
        scheduler = SimpleNamespace(
            attn_tp_cpu_group=None,
            token_to_kv_pool_allocator=SimpleNamespace(page_size=1),
        )
        queue = SimpleNamespace(queue=[], _deferred_releases=[])
        with (
            tpu_envs.SGLANG_RAIDEN_PIPELINE_TRANSFER.override(pipeline),
            patch.object(
                stage_pool_builder,
                "stage_pool_layout",
                lambda pool, stage, stages: SimpleNamespace(page_bytes=1),
            ),
            patch.object(stage_pool_builder, "build_stage_pool", MagicMock()),
            patch.object(dram_offload_hooks, "swa_host_pool", return_value=None),
        ):
            return dram_offload_hooks.attach_dram_offload_extension(
                cache=cache, channel=channel, scheduler=scheduler, decode_queue=queue
            )

    def test_behind_a_pipeline_prefill_it_does_and_copies_nothing_ahead(self):
        cache, _ = full_cache()
        cache._write_back_copy_ahead = object()
        extension = self._attach(cache, pipeline=True)
        self.assertTrue(extension.serves_from_chips)
        self.assertTrue(dram_offload_hooks._serves_from_chips(cache))
        self.assertIsNone(cache._write_back_copy_ahead)

    def test_behind_a_tensor_parallel_prefill_it_does_not(self):
        cache, _ = full_cache()
        window = cache._write_back_copy_ahead = object()
        extension = self._attach(cache, pipeline=False)
        self.assertFalse(extension.serves_from_chips)
        self.assertFalse(dram_offload_hooks._serves_from_chips(cache))
        self.assertIs(cache._write_back_copy_ahead, window)

    def test_a_prefill_never_does(self):
        cache, _ = full_cache()
        cache.cache_controller.decode_dram_extension = (
            dram_offload_hooks.PrefillDramOffloadExtension(recall=None, push=None)
        )
        self.assertFalse(dram_offload_hooks._serves_from_chips(cache))


if __name__ == "__main__":
    unittest.main()
