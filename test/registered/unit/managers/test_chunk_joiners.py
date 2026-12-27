"""The chunk of a long prompt is cut only for waiting requests that memory admits:
`PrefillAdder.joiners_admitted` against the pass itself, over real pools and a real tree."""

import random
import unittest
from array import array
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.managers.schedule_batch import Req
from sglang.srt.managers.schedule_policy import (
    AddReqResult,
    PrefillAdder,
    SchedulePolicy,
)
from sglang.srt.mem_cache.base_prefix_cache import (
    InsertParams,
    evictable_by_sub_pool,
)
from sglang.srt.mem_cache.common import match_kv_cache
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.unified_allocator_fixtures import build_swa_cache

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

PAGE = 4
WINDOW = 2 * PAGE
CHUNK = 256


def _ids(base, n):
    return array("q", range(base, base + n))


class _Pool:
    """A small Full+SWA pool with its tree; every prompt draws its own token ids."""

    def __init__(self):
        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
        self.allocator, self.cache = build_swa_cache(
            occupancy=1, page_size=PAGE, window=WINDOW
        )
        self.next_id = 1_000_000

    def ids(self, n):
        self.next_id += 10_000
        return _ids(self.next_id, n)

    def cached(self, pages):
        """A prefix of ``pages`` pages in the tree, evictable."""
        ids = self.ids(pages * PAGE)
        rows = self.allocator.alloc(len(ids))
        assert rows is not None
        self.cache.insert(InsertParams(key=RadixKey(ids), value=rows))
        return ids

    def request(self, rid, prefix, new, max_new_tokens=1):
        req = Req(
            rid=rid,
            origin_input_text="",
            origin_input_ids=prefix + self.ids(new),
            sampling_params=SamplingParams(
                temperature=0, max_new_tokens=max_new_tokens
            ),
        )
        match_kv_cache(req, self.cache)
        return req

    def continuing(self, done_pages, rest):
        """A prompt between two chunks: its computed pages are in the tree and
        locked, its row is bound."""
        req = self.request("prompt", self.cached(done_pages), rest)
        req.refresh_fill_ids()
        req.lock = self.cache.lock(req.last_node)
        req.kv.req_pool_idx = 0
        assert req.prefix_len == done_pages * PAGE
        return req

    def adder(self, chunk=CHUNK):
        return PrefillAdder(
            PAGE,
            self.cache,
            self.allocator,
            SimpleNamespace(reqs=[], batch_size=lambda: 0, is_empty=lambda: True),
            1.0,
            1 << 20,
            chunk,
        )

    def hold(self, pages):
        """Rows nothing evicts, as those of requests whose KV waits for the decode."""
        assert not pages or self.allocator.alloc(pages * PAGE) is not None

    def locks(self):
        """What the tree could give back: a lock left behind lowers it."""
        return evictable_by_sub_pool(self.cache, self.allocator)


def _run_pass(pool, adder, prompt, waiting, chunk):
    """The scheduler's own calls: the chunk at ``chunk`` tokens, then the queue."""
    adder.chunked_req_limit = chunk
    adder.add_chunked_req(prompt)
    if adder.can_run_list != [prompt]:
        return 0
    for req in waiting:
        if adder.budget_state() == AddReqResult.OTHER:
            break
        req.init_next_round_input(pool.cache, defer_cow_slot=True)
        if adder.add_one_req(req, True, None) != AddReqResult.CONTINUE:
            break
    return len(adder.can_run_list) - 1


def _budget(adder):
    budget = adder.memory_budget
    return (
        budget.total_offset,
        budget.current_offset,
        dict(budget.window_offsets),
        dict(budget.window_current_offsets),
        budget.pending_request_rows,
        adder.rem_chunk_tokens,
        adder.rem_input_tokens,
    )


class TestJoinersAdmitted(CustomTestCase):
    def _counts(self, build, *groups, holds=range(0, 95)):
        """For each number of held pages: how many of each group of requests
        ``build(pool)`` names memory admits beside the prompt."""
        counts = []
        for hold in holds:
            pool = _Pool()
            prompt, requests = build(pool)
            pool.hold(hold)
            adder = pool.adder()
            before, locks = _budget(adder), pool.locks()
            counts.append(
                tuple(
                    adder.joiners_admitted(prompt, [requests[r] for r in group], PAGE)
                    for group in groups
                )
            )
            # It only asks.
            self.assertEqual((_budget(adder), pool.locks()), (before, locks))
            self.assertEqual(adder.can_run_list, [])
        return counts

    def test_the_rest_of_the_prompt_comes_first(self):
        """A request that fits the pool is refused where the prompt still needs
        that room."""

        def build(rest):
            return lambda pool: (
                pool.continuing(2, rest * PAGE),
                {"short": pool.request("short", array("q"), 2 * PAGE)},
            )

        long, last = (self._counts(build(rest), ["short"]) for rest in (30, 1))
        self.assertEqual(set(long), {(0,), (1,)})
        # Refused from fewer held pages on, and from there on always.
        self.assertEqual(long, sorted(long, reverse=True))
        self.assertGreaterEqual(sum(b > a for a, b in zip(long, last)), 10)

    def test_joiners_add_up_and_the_first_refused_ends_the_pass(self):
        def build(pool):
            return pool.continuing(2, 10 * PAGE), {
                "big": pool.request("big", array("q"), 20 * PAGE),
                "too": pool.request("too", array("q"), 20 * PAGE),
                "small": pool.request("small", array("q"), PAGE),
            }

        counts = self._counts(
            build, ["big"], ["too"], ["big", "too", "small"], ["big", "small"]
        )
        # Room for one of the big ones, and for the small one beside it.
        self.assertGreaterEqual(counts.count((1, 1, 1, 2)), 5, counts)
        self.assertIn((1, 1, 3, 2), counts)
        self.assertIn((0, 0, 0, 0), counts)

    def test_a_joiners_prefix_is_no_room_for_the_next_one(self):
        """The cached prefix a joiner runs on stays while it runs."""

        def build(pool):
            prefix = pool.cached(20)
            return pool.continuing(2, 10 * PAGE), {
                "warm": pool.request("warm", prefix, PAGE),
                "tiny": pool.request("tiny", array("q"), PAGE),
                "cold": pool.request("cold", array("q"), 20 * PAGE),
            }

        counts = self._counts(
            build,
            ["cold"],
            ["tiny", "cold"],
            ["warm", "cold"],
            holds=range(0, 75),
        )
        # Alone, or behind one with no prefix, it takes the pages of the idle one.
        self.assertGreaterEqual(counts.count((1, 2, 1)), 5, counts)

    def test_a_host_hit_takes_the_rows_it_is_loaded_into(self):
        """It computes one page, and needs memory for the pages it loads too, for
        itself and against the requests behind it."""

        def build(pool):
            hit = pool.request("hit", array("q"), 12 * PAGE)
            hit.host_hit_length = 11 * PAGE
            hit.matched_window_host_hit_lengths = {
                name: WINDOW for name in pool.allocator.window_pool_names()
            }
            return pool.continuing(2, 10 * PAGE), {
                "hit": hit,
                "page": pool.request("page", array("q"), PAGE),
                "next": pool.request("next", array("q"), 12 * PAGE),
            }

        counts = self._counts(
            build, ["hit"], ["page"], ["hit", "next"], ["page", "next"]
        )
        # A held page takes room in the full and in the window pool: 11 loaded
        # pages are worth about half as many of them.
        hit, page = (sum(c[i] == 1 for c in counts) for i in (0, 1))
        self.assertGreaterEqual(page - hit, 5)
        hit, page = (sum(c[i] == 2 for c in counts) for i in (2, 3))
        self.assertGreaterEqual(page - hit, 5)

    def test_a_host_hit_longer_than_the_chunk_joins(self):
        """What it loads is no compute: only its one new page has to fit the pass."""
        pool = _Pool()
        prompt = pool.continuing(2, 10 * PAGE)
        hit = pool.request("hit", array("q"), 12 * PAGE)
        adder = pool.adder(chunk=4 * PAGE)
        self.assertEqual(adder.joiners_admitted(prompt, [hit], PAGE), 0)
        hit.host_hit_length = 11 * PAGE
        hit.matched_window_host_hit_lengths = {
            name: WINDOW for name in pool.allocator.window_pool_names()
        }
        self.assertEqual(adder.joiners_admitted(prompt, [hit], PAGE), 1)

    def test_locks_are_returned_when_a_check_fails(self):
        pool = _Pool()
        prompt = pool.continuing(2, 10 * PAGE)
        warm = pool.request("warm", pool.cached(5), PAGE)
        adder, locks = pool.adder(), pool.locks()
        budget = adder.memory_budget
        with patch.object(adder, "_select_prefill_admission", side_effect=ValueError):
            with self.assertRaises(ValueError):
                adder.joiners_admitted(prompt, [warm], PAGE)
        self.assertIs(adder.memory_budget, budget)
        self.assertEqual(pool.locks(), locks)

    def test_agrees_with_the_pass_on_random_pools(self):
        """What it promises is what the pass admits, at any fill of the pool."""
        seen = {"none": 0, "some": 0, "all": 0}
        for seed in range(300):
            rng = random.Random(seed)
            pool = _Pool()
            pages = [rng.randint(1, 8) for _ in range(rng.randint(0, 4))]
            prefixes = [pool.cached(n) for n in pages]
            prompt = pool.continuing(rng.randint(1, 6), rng.randint(1, 30) * PAGE + 1)
            pool.hold(rng.randint(30, 90 - sum(pages)))
            waiting = [
                pool.request(
                    f"r{i}",
                    rng.choice([array("q"), *prefixes]),
                    rng.randint(1, 10 * PAGE),
                    max_new_tokens=rng.choice([1, 1, 9]),
                )
                for i in range(rng.randint(1, 5))
            ]
            chunk = rng.randint(1, 4) * PAGE
            adder = pool.adder()
            before, locks = _budget(adder), pool.locks()
            count = adder.joiners_admitted(prompt, waiting, chunk)
            with self.subTest(seed=seed):
                self.assertEqual((_budget(adder), pool.locks()), (before, locks))
                self.assertEqual(count, _run_pass(pool, adder, prompt, waiting, chunk))
            key = "none" if not count else "all" if count == len(waiting) else "some"
            seen[key] += 1
        # The cases are not all of one kind.
        self.assertGreater(min(seen.values()), 40, seen)


class TestTheChunkIsCutForAdmittedRequestsOnly(CustomTestCase):
    """The policy, its chunk sharer and the adder together, as the scheduler
    calls them."""

    def _pass(self, pool, prompt, waiting, *, asks_memory=True):
        policy = SchedulePolicy(
            "lpf", pool.cache, False, False, False, prefill_chunk_share_min_tokens=PAGE
        )
        adder = pool.adder(chunk=16 * PAGE)
        limit = policy.continuing_chunk_limit(
            prompt,
            waiting,
            adder.rem_chunk_tokens,
            PAGE,
            processed_tokens=0,
            **dict(admitted=partial(adder.joiners_admitted, prompt))
            if asks_memory
            else {},
        )
        joined = _run_pass(pool, adder, prompt, waiting, limit)
        return joined, sum(r.extend_len for r in adder.can_run_list) // PAGE

    def _step(self, hold, *news, **kwargs):
        """(requests that joined, pages of the step) with ``hold`` pages held and
        requests of ``news`` pages waiting."""
        pool = _Pool()
        prompt = pool.continuing(2, 30 * PAGE)
        waiting = [
            pool.request(f"r{i}", array("q"), new * PAGE) for i, new in enumerate(news)
        ]
        pool.hold(hold)
        return self._pass(pool, prompt, waiting, **kwargs)

    def test_the_step_is_as_full_as_the_prompt_alone_makes_it(self):
        """The prompt gives up the pages of those that join, and no others."""
        joined, lost = set(), 0
        for hold in range(0, 95):
            with self.subTest(hold=hold):
                _, alone = self._step(hold)
                count, pages = self._step(hold, 5, 6)
                self.assertEqual(pages, 16 if count else alone)
            joined.add(count)
            # What it did before: a chunk cut for requests that did not join.
            before = self._step(hold, 5, 6, asks_memory=False)
            self.assertEqual(before[0], count)
            lost += before[1] < pages
        self.assertEqual(joined, {0, 1, 2})
        self.assertGreaterEqual(lost, 10)


if __name__ == "__main__":
    unittest.main()
