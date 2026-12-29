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
from sglang_tpu.hicache_write_back_copy_ahead import attach_copy_ahead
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

    def test_explicit_local_window_keeps_served_prefix_on_host_after_eviction(self):
        cache, allocator = full_cache()
        with tpu_envs.SGLANG_TPU_HICACHE_WRITE_BACK_COPY_AHEAD_TOKENS.override(16):
            attach_copy_ahead(cache=cache, chunked_prefill_size=8)
            window = cache._write_back_copy_ahead
            extension = self._attach(cache, pipeline=True)
        self.assertIsNotNone(window)
        self.assertIs(cache._write_back_copy_ahead, window)
        self.assertTrue(extension.serves_from_chips)
        # Both the explicit budget and the pipeline override are out of scope.
        # Demotion must still use the policy fixed at attachment.
        first = list(range(100, 116))
        insert_tokens(cache, allocator, first)
        with hooked_eviction():
            result = cache.evict(EvictParams(num_tokens=len(first)))
        self.assertEqual(result.num_tokens_evicted, len(first))
        self.assertEqual(device_hit(cache, first), 0)
        self.assertEqual(host_hit(cache, first), len(first))
        self.assertEqual(cache.cache_controller.host.used, len(first))
        self.assertEqual(allocator.available_size(), 64)
        self.assertFalse(cache.cache_controller.ack_write_queue)
        self.assertFalse(cache.cache_controller.write_queue)

    def test_landed_copy_is_demoted_without_a_second_write(self):
        cache, allocator = full_cache()
        with tpu_envs.SGLANG_TPU_HICACHE_WRITE_BACK_COPY_AHEAD_TOKENS.override(16):
            attach_copy_ahead(cache=cache, chunked_prefill_size=8)
            self._attach(cache, pipeline=True)
        window = cache._write_back_copy_ahead
        prefix = list(range(16))
        insert_tokens(cache, allocator, prefix)
        window.refill()
        cache.flush_pending_backups()
        self.assertEqual(len(window.pending_node_ids), 1)
        self.assertEqual(cache.cache_controller.host.used, len(prefix))
        cache.writing_check(write_back=True)
        window.refill()
        self.assertEqual(window.pending_node_ids, set())
        with (
            hooked_eviction(),
            patch.object(
                cache.cache_controller,
                "write",
                side_effect=AssertionError("duplicate write"),
            ),
        ):
            cache.evict(EvictParams(num_tokens=len(prefix)))
        window.refill()
        self.assertEqual(host_hit(cache, prefix), len(prefix))
        self.assertEqual(device_hit(cache, prefix), 0)
        self.assertEqual(allocator.available_size(), 64)
        cache.evict_host(len(prefix), FULL)
        self.assertEqual(cache.cache_controller.host.used, 0)

    def test_unset_zero_or_unavailable_window_keeps_evictions_on_chips(self):
        for budget, attached in [(None, True), (0, True), (-1, True), (8, False)]:
            with self.subTest(budget=budget, attached=attached):
                cache, allocator = full_cache()
                with tpu_envs.SGLANG_TPU_HICACHE_WRITE_BACK_COPY_AHEAD_TOKENS.override(
                    budget
                ):
                    if attached:
                        attach_copy_ahead(cache=cache, chunked_prefill_size=8)
                    self._attach(cache, pipeline=True)
                self.assertIsNone(cache._write_back_copy_ahead)
                tokens = list(range(100, 116))
                insert_tokens(cache, allocator, tokens)
                with hooked_eviction():
                    result = cache.evict(EvictParams(num_tokens=len(tokens)))
                self.assertEqual(result.num_tokens_evicted, len(tokens))
                self.assertTrue(host_is_untouched(cache))

    def test_local_window_is_independent_of_stage_pool_and_reclaims_old_hosts(self):
        cache, allocator = full_cache(kv_size=64, host_capacity=16)
        with tpu_envs.SGLANG_TPU_HICACHE_WRITE_BACK_COPY_AHEAD_TOKENS.override(8):
            attach_copy_ahead(cache=cache, chunked_prefill_size=8)
            extension = self._attach(cache, pipeline=True)
        old = []
        with hooked_eviction():
            for i in range(5):
                tokens = list(range(100 * (i + 1), 100 * (i + 1) + 16))
                insert_tokens(cache, allocator, tokens)
                cache.evict(EvictParams(num_tokens=len(tokens)))
                self.assertEqual(host_hit(cache, tokens), len(tokens))
                for previous in old:
                    self.assertEqual(host_hit(cache, previous), 0)
                self.assertEqual(cache.cache_controller.host.used, len(tokens))
                self.assertEqual(allocator.available_size(), 64)
                old.append(tokens)
        self.assertIs(
            cache.cache_controller.decode_dram_extension.landing, extension.landing
        )

    def test_explicit_window_does_not_change_tensor_parallel_insertion_policy(self):
        cache, _ = full_cache()
        with tpu_envs.SGLANG_TPU_HICACHE_WRITE_BACK_COPY_AHEAD_TOKENS.override(8):
            attach_copy_ahead(cache=cache, chunked_prefill_size=8)
            window = cache._write_back_copy_ahead
            extension = self._attach(cache, pipeline=False)
        self.assertFalse(extension.serves_from_chips)
        self.assertIsNotNone(window)
        self.assertIs(cache._write_back_copy_ahead, window)
        req = SimpleNamespace()
        dram_offload_hooks._decode_add(
            MagicMock(), SimpleNamespace(tree_cache=cache), req
        )
        self.assertTrue(req.skip_radix_cache_insert)

    def test_a_prefill_never_does(self):
        cache, _ = full_cache()
        cache.cache_controller.decode_dram_extension = (
            dram_offload_hooks.PrefillDramOffloadExtension(recall=None, push=None)
        )
        self.assertFalse(dram_offload_hooks._serves_from_chips(cache))


if __name__ == "__main__":
    unittest.main()
