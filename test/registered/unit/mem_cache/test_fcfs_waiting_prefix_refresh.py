import time
import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.managers import schedule_policy as sched
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.managers.schedule_policy import SchedulePolicy
from sglang.srt.mem_cache.allocator import TokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import (
    EvictParams,
    InsertParams,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, ReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

OLDER_PREFIX = [1, 2, 3, 4]
NEWER_PREFIX = [5, 6, 7, 8]


class TestFcfsWaitingPrefixRefresh(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        torch.set_default_device(None)

    def _run_and_evict_one_prefix(
        self, eviction_policy, second_refresh_time=None, bootstrap=False
    ):
        kv_cache = MHATokenToKVPool(
            size=16,
            page_size=1,
            dtype=torch.float16,
            head_num=1,
            head_dim=8,
            layer_num=1,
            device="cpu",
            enable_memory_saver=False,
        )
        allocator = TokenToKVPoolAllocator(
            size=16,
            dtype=torch.float16,
            device="cpu",
            kvcache=kv_cache,
            need_sort=False,
        )
        cache = RadixCache(
            CacheInitParams(
                disable=False,
                req_to_token_pool=ReqToTokenPool(
                    size=8, max_context_len=64, device="cpu", enable_memory_saver=False
                ),
                token_to_kv_pool_allocator=allocator,
                page_size=1,
                eviction_policy=eviction_policy,
                enable_kv_cache_events=False,
            )
        )
        for tokens, slots in (
            (OLDER_PREFIX, [10, 11, 12, 13]),
            (NEWER_PREFIX, [20, 21, 22, 23]),
        ):
            cache.insert(
                InsertParams(
                    key=RadixKey(array("q", tokens)),
                    value=torch.tensor(slots, dtype=torch.int64),
                )
            )
            time.sleep(0.005)
        queue = [
            Req(rid, "", array("q", tokens + [9]), SamplingParams())
            for rid, tokens in ((1, OLDER_PREFIX), (2, NEWER_PREFIX))
        ]
        publish(
            ServerArgs(model_path="dummy", radix_eviction_policy=eviction_policy),
            role="test",
        )
        policy = SchedulePolicy("fcfs", cache, False, False, False)
        # Isolate the scheduler clock from the radix cache's recency timestamps.
        with patch("sglang.srt.managers.schedule_policy.time", create=True) as clock:
            clock.monotonic.return_value = 100.0
            queue = policy.calc_priority(queue)
            if bootstrap:
                cache.touch_prefix(RadixKey(array("q", NEWER_PREFIX)))
                queue[0].arrival_seq = 0
                with patch.object(
                    sched,
                    "get_disagg",
                    return_value=SimpleNamespace(disaggregation_mode="prefill"),
                ):
                    policy.calc_priority(queue[1:], bootstrap_queue=queue[:1])
            elif second_refresh_time is not None:
                cache.touch_prefix(RadixKey(array("q", NEWER_PREFIX)))
                clock.monotonic.return_value = second_refresh_time
                queue = policy.calc_priority(queue)
        cache.evict(EvictParams(num_tokens=len(OLDER_PREFIX)))
        return [
            cache.match_prefix(
                MatchPrefixParams(key=RadixKey(array("q", tokens)))
            ).device_prefix_len
            for tokens in (OLDER_PREFIX, NEWER_PREFIX)
        ]

    def test_lru_evicts_the_prefix_furthest_from_admission(self):
        # state_cost keeps Full KV in recency order, so it takes the same refresh.
        for policy in ("lru", "state_cost"):
            with self.subTest(policy=policy):
                self.assertEqual(self._run_and_evict_one_prefix(policy), [4, 0])

    def test_bootstrap_arrival_protects_a_cached_prefix_before_next_pass(self):
        self.assertEqual(self._run_and_evict_one_prefix("lru", bootstrap=True), [4, 0])
        self.assertEqual(
            self._run_and_evict_one_prefix("state_cost", bootstrap=True), [0, 4]
        )

    def test_rank_local_clock_does_not_change_eviction(self):
        before_interval = self._run_and_evict_one_prefix("lru", 100.49)
        after_interval = self._run_and_evict_one_prefix("lru", 100.51)
        self.assertEqual(before_interval, [0, 4])
        self.assertEqual(after_interval, before_interval)

    def test_mru_keeps_plain_order(self):
        # MRU evicts the most recent first, so a refresh would invert its intent.
        self.assertEqual(self._run_and_evict_one_prefix("mru"), [4, 0])


class TestBootstrapArrivalRefresh(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="test")
        self.cache = RadixCache.create_simulated()
        self.policy = SchedulePolicy("fcfs", self.cache, False, False, False)
        self.disagg = SimpleNamespace(disaggregation_mode="prefill")
        self.memory = SimpleNamespace(radix_eviction_policy="lru")
        self.touched = []
        self.enterContext(patch.object(sched, "get_disagg", return_value=self.disagg))
        self.enterContext(patch.object(sched, "get_memory", return_value=self.memory))
        self.enterContext(
            patch.object(
                sched,
                "touch_waiting_prefix",
                new=lambda req, cache: self.touched.append(req.arrival_seq),
            )
        )
        self.enterContext(
            sched.envs.SGLANG_ENABLE_WAITING_PREFIX_REFRESH.override(True)
        )

    def check_refresh(self, bootstrap, expected, waiting=()):
        def rows(seqs):
            return [SimpleNamespace(arrival_seq=i) for i in seqs]

        self.touched.clear()
        requests = rows(waiting)
        self.assertEqual(
            self.policy.calc_priority(requests, bootstrap_queue=rows(bootstrap)),
            requests,
        )
        self.assertEqual(self.touched, expected)

    def test_only_new_rows_between_full_passes(self):
        with patch.object(sched, "WAITING_PREFIX_REFRESH_INTERVAL", 4):
            self.check_refresh([0, 1], [1, 0, 9, 8], [8, 9])
            self.check_refresh([0, 1, 2, 3], [3, 2], [8, 9])
            self.check_refresh([3, 2, 0, None], [])
            self.check_refresh([2, 0, None], [])
            self.check_refresh([0, None], [None, 0, 9, 8], [8, 9])

    def test_cap_exposes_rows_without_reading_the_tail(self):
        with sched.envs.SGLANG_WAITING_PREFIX_REFRESH_BOOTSTRAP_MAX.override(2):
            queue = iter(SimpleNamespace(arrival_seq=i) for i in (4, 7, 2))
            self.policy.calc_priority([], bootstrap_queue=queue)
            self.assertEqual(self.touched, [7, 4])
            self.assertEqual(next(queue).arrival_seq, 2)
            self.check_refresh([7, 2, 8], [2])
            self.check_refresh([], [])
            self.check_refresh([7], [7])
            self.assertEqual(self.policy._bootstrap_arrivals, {7})

    def test_disabled_and_ineligible_paths(self):
        with sched.envs.SGLANG_WAITING_PREFIX_REFRESH_BOOTSTRAP_MAX.override(0):
            self.check_refresh([0], [9], [9])
        with sched.envs.SGLANG_ENABLE_WAITING_PREFIX_REFRESH.override(False):
            self.check_refresh([1], [], [9])
        self.disagg.disaggregation_mode = "decode"
        self.check_refresh([2], [], [9])
        self.disagg.disaggregation_mode = "prefill"
        for eviction in ("mru", "fifo", "joint_lru", "state_cost"):
            self.memory.radix_eviction_policy = eviction
            self.check_refresh([3], [], [9])
        self.memory.radix_eviction_policy = "lru"
        with patch.object(self.cache, "supports_prefix_sharing", return_value=False):
            self.check_refresh([4], [])
        with patch.object(self.cache, "supports_fast_match_prefix", return_value=True):
            self.check_refresh([5], [])
        self.policy._touch_waiting_prefixes(
            sched.CacheAwarePolicy.LPM, [], [SimpleNamespace(arrival_seq=6)]
        )
        self.assertEqual(self.touched, [])
        self.check_refresh([0], [0])


if __name__ == "__main__":
    unittest.main()
