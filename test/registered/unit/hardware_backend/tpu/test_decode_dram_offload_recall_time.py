"""What a stage expects a recall's pull to take (recall_time.py), and what
its vote on a recall makes of it (StageRecallOps.too_slow): a request waits
for a pull only when that is expected to be faster than computing the prefix.

The estimate alone first, then two prefill stages against a decode with the
fixtures of the pairing test: the stages' clock is the test's, and the
pipeline's cost of a prefix is given."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import test_decode_dram_offload_stage_pair as pairing

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.disaggregation.decode_dram_offload import (
    dram_offload_hooks,
    offload_trace,
)
from sglang_tpu.disaggregation.decode_dram_offload.recall_time import (
    RECENT_PULLS,
    PullTime,
)
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.testing.decode_dram_offload import host_hit

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

LAG = pairing.LAG


class TestPullTime(CustomTestCase):
    def test_without_a_pull_there_is_no_estimate(self):
        estimate = PullTime()
        self.assertIsNone(estimate.seconds(100))
        self.assertIsNone(estimate.parts)

    def test_a_small_pull_says_nothing_about_a_page(self):
        """The rule this replaces multiplied the last pull's seconds per page:
        12 pages in 0.3 s made 736 pages 18.4 s."""
        estimate = PullTime()
        estimate.landed(12, 0.3)
        self.assertEqual(estimate.parts, (0.3, 0.0))
        for pages in (1, 12, 736, 5000):
            self.assertEqual(estimate.seconds(pages), 0.3)

    def test_pulls_of_one_size_are_a_fixed_time(self):
        estimate = PullTime()
        for seconds in (0.4, 1.0, 0.5, 0.6, 0.5):
            estimate.landed(81, seconds)
        self.assertEqual(estimate.parts, (0.5, 0.0))
        self.assertEqual(estimate.seconds(1315), 0.5)

    def test_a_fixed_and_a_per_page_part_are_told_apart(self):
        estimate = PullTime()
        for pages in (12, 81, 400, 1300, 2858):
            estimate.landed(pages, 0.4 + 0.0002 * pages)
        fixed, per_page = estimate.parts
        self.assertAlmostEqual(fixed, 0.4)
        self.assertAlmostEqual(per_page, 0.0002)
        self.assertAlmostEqual(estimate.seconds(1000), 0.6)
        self.assertAlmostEqual(estimate.seconds(1), 0.4002)

    def test_one_odd_pull_moves_neither_part(self):
        for odd in ((81, 9.0), (2858, 30.0), (12, 0.0), (5, 4.0)):
            with self.subTest(odd=odd):
                estimate = PullTime()
                for pages in (12, 81, 122, 400, 988, 1300, 2858):
                    estimate.landed(pages, 0.4 + 0.0002 * pages)
                estimate.landed(*odd)
                self.assertAlmostEqual(estimate.seconds(500), 0.5, delta=0.05)
                self.assertAlmostEqual(estimate.seconds(2858), 0.97, delta=0.1)

    def test_live_landing_times_do_not_make_a_large_offer_slow(self):
        """Single pulls of one stage, seen live (pages, seconds): their times
        hardly follow their sizes. The offers that were given up after such
        pulls, of 228 to 736 pages, would have taken about half a second."""
        seen = [
            (73, 0.014),
            (122, 1.017),
            (988, 0.372),
            (73, 0.067),
            (122, 0.417),
            (1162, 0.904),
            (2858, 0.473),
            (122, 0.842),
            (1427, 1.239),
            (2858, 0.865),
            (73, 0.045),
            (12, 0.3),
        ]
        for last in range(1, len(seen) + 1):
            estimate = PullTime()
            for pages, seconds in seen[:last]:
                estimate.landed(pages, seconds)
            for offer in (228, 391, 516, 736):
                with self.subTest(after=seen[last - 1], offer=offer):
                    # The slowest of them took 1.3 s, and no offer is
                    # expected to take longer than the pulls that were seen.
                    self.assertLessEqual(estimate.seconds(offer), 1.3)

    def test_nothing_is_expected_beyond_the_largest_pull(self):
        """Two small pulls a second apart are a steep line: not followed to
        sizes nobody pulled."""
        estimate = PullTime()
        estimate.landed(12, 0.05)
        estimate.landed(81, 1.0)
        self.assertGreater(estimate.parts[1], 0.005)
        self.assertLessEqual(estimate.seconds(81), 1.0)
        self.assertEqual(estimate.seconds(5000), estimate.seconds(81))
        # Once a large one landed, its size is known.
        estimate.landed(5000, 1.5)
        self.assertLessEqual(estimate.seconds(5000), 1.5 + 1e-9)
        self.assertGreater(estimate.seconds(5000), estimate.seconds(81))

    def test_neither_part_is_below_zero(self):
        """A line through pulls that got faster with their size, or through
        ones that cost nothing at no size."""
        falling = PullTime()
        for pages, seconds in ((12, 1.0), (81, 0.8), (400, 0.2)):
            falling.landed(pages, seconds)
        self.assertEqual(falling.parts, (0.8, 0.0))
        steep = PullTime()
        for pages, seconds in ((73, 0.014), (122, 1.017)):
            steep.landed(pages, seconds)
        fixed, per_page = steep.parts
        self.assertEqual(fixed, 0.0)
        self.assertGreater(per_page, 0.0)
        # Between what the two took, not beyond the slower.
        self.assertTrue(0.014 < steep.seconds(122) < 1.017)
        self.assertEqual(steep.seconds(736), steep.seconds(122))

    def test_a_slow_store_is_expected_to_be_slow(self):
        # Slow whatever the size.
        every = PullTime()
        for pages in (12, 81, 400):
            every.landed(pages, 30.0 + 0.0002 * pages)
        self.assertGreater(every.seconds(12), 29.0)
        self.assertGreater(every.seconds(1300), 29.0)
        # Slow by the page: a small pull is still worth its wait, a large one
        # is not.
        by_page = PullTime()
        for pages in (12, 81, 400, 1300):
            by_page.landed(pages, 0.4 + 0.02 * pages)
        self.assertLess(by_page.seconds(12), 1.0)
        self.assertAlmostEqual(by_page.seconds(1300), 26.4)

    def test_a_given_up_recall_shrinks_the_estimate(self):
        estimate = PullTime()
        for pages in (12, 81, 400, 1300):
            estimate.landed(pages, 30.0 + 0.02 * pages)
        before = estimate.seconds(400)
        estimate.shrink(0.5)
        self.assertAlmostEqual(estimate.seconds(400), before / 2)
        fixed, per_page = estimate.parts
        self.assertAlmostEqual(fixed, 15.0)
        self.assertAlmostEqual(per_page, 0.01)
        # Nothing to shrink is nothing, and the first pull is taken whole.
        empty = PullTime()
        empty.shrink(0.5)
        self.assertIsNone(empty.seconds(1))
        empty.landed(16, 2.0)
        self.assertEqual(empty.seconds(16), 2.0)

    def _given_up_until_begun(self, estimate, pages, limit):
        given_up = 0
        while estimate.seconds(pages) > limit:
            estimate.shrink(0.8)
            given_up += 1
        return given_up

    def test_a_store_that_stays_slow_costs_one_wait_in_many_recalls(self):
        """The pull begun on the shrunk estimate lands as slow as the ones
        before it: the estimate is whole again, at once."""
        estimate = PullTime()
        for pages in (12, 81, 400, 1300):
            estimate.landed(pages, 30.0 + 0.0002 * pages)
        for _ in range(3):
            self.assertEqual(self._given_up_until_begun(estimate, 400, 2.0), 13)
            self.assertLess(estimate.seconds(1300), 2.0)
            estimate.landed(400, 30.0)
            self.assertAlmostEqual(estimate.seconds(400), 30.0, delta=0.5)
            self.assertAlmostEqual(estimate.seconds(12), 30.0, delta=0.5)

    def test_a_store_that_got_fast_again_is_believed_at_its_first_pull(self):
        estimate = PullTime()
        for pages in (12, 81, 400, 1300, 81, 400, 12, 1300):
            estimate.landed(pages, 30.0 + 0.0002 * pages)
        self.assertEqual(self._given_up_until_begun(estimate, 400, 2.0), 13)
        estimate.landed(400, 0.5)
        for pages in (12, 400, 1300, 5000):
            self.assertAlmostEqual(estimate.seconds(pages), 0.5, delta=0.01)

    def test_an_odd_pull_is_believed_only_where_recalls_were_given_up(self):
        """One fast pull among slow ones is an odd one, unless recalls were
        being given up: then it is the only news of the store."""
        estimate = PullTime()
        for pages in (12, 81, 400, 1300):
            estimate.landed(pages, 30.0)
        estimate.landed(400, 0.5)
        self.assertEqual(estimate.seconds(400), 30.0)
        # And a slow pull among fast ones never gives a recall up.
        estimate = PullTime()
        for pages in (12, 81, 400, 1300):
            estimate.landed(pages, 0.5)
        estimate.landed(400, 30.0)
        self.assertEqual(estimate.seconds(400), 0.5)

    def test_only_the_recent_pulls_count(self):
        estimate = PullTime()
        for _ in range(RECENT_PULLS):
            estimate.landed(100, 30.0)
        self.assertEqual(estimate.seconds(100), 30.0)
        for _ in range(RECENT_PULLS):
            estimate.landed(100, 0.5)
        self.assertEqual(estimate.seconds(100), 0.5)

    def test_more_pages_never_take_less(self):
        estimate = PullTime()
        for pages, seconds in ((2858, 0.47), (73, 0.9), (122, 1.0), (988, 0.4)):
            estimate.landed(pages, seconds)
        times = [estimate.seconds(pages) for pages in (1, 73, 500, 2858, 9000)]
        self.assertEqual(times, sorted(times))
        self.assertGreaterEqual(times[0], 0.0)


class TestAStageVotesByWhatItsPullsTook(CustomTestCase):
    """A session of 16 pages is stored on the decode and returns as room 7;
    the pipeline would take ``LIMIT_S`` to compute it again."""

    LIMIT_S = 2.0
    LOGGER = offload_trace.logger.name

    _serve_and_push = (
        pairing.TestPipelinePrefillAgainstTensorParallelDecode._serve_and_push
    )
    _stored_then_returning = (
        pairing.TestPipelinePrefillAgainstTensorParallelDecode._stored_then_returning
    )
    _events = staticmethod(pairing.TestTrace._events)

    def setUp(self):
        self.addCleanup(dram_offload_hooks._traced_prefills.clear)
        self.SESSION = list(range(100, 116))
        self.now = 1000.0

    def _pair(self):
        pair = pairing._Pair(self)
        # The stages' module, as the pair loaded it; its clock is the test's.
        from sglang_tpu.disaggregation.decode_dram_offload import stage_prefill_ops

        self.decay = stage_prefill_ops._ESTIMATE_DECAY
        patcher = patch.object(
            stage_prefill_ops, "time", SimpleNamespace(monotonic=lambda: self.now)
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        cost = SimpleNamespace(
            prefill_ms=lambda prefix, tokens, stages: 1e3 * self.LIMIT_S
        )
        for stage in pair.stages:
            stage.scheduler.scheduler_extension = SimpleNamespace(chunk_cost=cost)
        return pair

    def _decide(self, pair):
        """The offer is evaluated and decided on every stage."""
        pair.ring_step(2 * LAG + 4, ready={"rid-7"})

    def _land(self, pair):
        pair.stage_transfers("received")
        pair.decode_transfers("sent")
        pair.ring_step(2 * LAG + 4, ready={"rid-7"})

    def _stats(self, pair, *names):
        return [
            tuple(stage.extension.workers.recall.stats[name] for name in names)
            for stage in pair.stages
        ]

    def test_cold_pull_commits_only_after_both_reads(self):
        with tpu_envs.SGLANG_PD_OFFLOAD_EARLY_COLD_TOKENS.override(16):
            pair = self._pair()
        for stage in pair.stages:
            stage.extension.recall._pull_time.landed(16, 0.3)
        self._stored_then_returning(pair)
        pair.ring_step(LAG + 2, ready={"rid-7"})
        self.assertEqual(self._stats(pair, "early_pulls", "pulls"), [(1, 0)] * 2)
        self.now += 0.3
        self._land(pair)
        self.assertEqual(self._stats(pair, "pulls", "late"), [(1, 0)] * 2)
        for stage in pair.stages:
            self.assertEqual(host_hit(stage.cache, self.SESSION), 16)

    def test_one_slow_store_keeps_the_normal_vote_on_a_cold_offer(self):
        with tpu_envs.SGLANG_PD_OFFLOAD_EARLY_COLD_TOKENS.override(16):
            pair = self._pair()
        for stage, delay in zip(pair.stages, (0.25, 3.0)):
            stage.extension.recall._pull_time.landed(16, delay)
        self._stored_then_returning(pair)
        self._decide(pair)
        self.assertEqual(self._stats(pair, "early_pulls", "too_slow"), [(0, 1)] * 2)

    def test_cold_vote_is_bound_to_first_estimate_and_queue_lifetime(self):
        with tpu_envs.SGLANG_PD_OFFLOAD_EARLY_COLD_TOKENS.override(16):
            pair = self._pair()
        ops = pair.stages[0].extension.recall
        self.assertFalse(ops.early_offer(1, 16))
        ops._pull_time.landed(16, 0.3)
        self.assertFalse(ops.early_offer(1, 16))
        self.assertFalse(ops.early_offer(2, 15))
        ops.drop_departed([])
        self.assertTrue(ops.early_offer(1, 16))
        ops.release_all()
        self.assertFalse(ops._early_votes)

    def test_the_first_recall_is_begun_and_its_time_is_kept(self):
        pair = self._pair()
        self._stored_then_returning(pair)
        self._decide(pair)
        self.assertEqual(self._stats(pair, "pulls", "too_slow"), [(0, 0)] * 2)
        self.assertTrue(all(stage.extension.recall._pulls for stage in pair.stages))
        self.now += 0.25
        self._land(pair)
        self.assertEqual(self._stats(pair, "pulls", "late"), [(1, 0)] * 2)
        for stage in pair.stages:
            recall = stage.extension.recall
            self.assertEqual(host_hit(stage.cache, self.SESSION), 16)
            self.assertAlmostEqual(recall._pull_time.seconds(16), 0.25)
            self.assertAlmostEqual(recall.stats["pull_fixed_ms"], 250.0)
            self.assertEqual(recall.stats["pull_page_us"], 0)
            self.assertAlmostEqual(recall.stats["landed_max_ms"], 250.0)

    def test_a_small_pull_before_does_not_make_the_offer_too_slow(self):
        """One page in half a second was 8 s for these 16 pages under the
        per-page rule, four times the pipeline's own time, and the prompt
        was computed again."""
        pair = self._pair()
        for stage in pair.stages:
            stage.extension.recall._pull_time.landed(1, 0.5)
        self.assertGreater(0.5 * 16, self.LIMIT_S)
        self._stored_then_returning(pair)
        self._decide(pair)
        self.now += 0.5
        self._land(pair)
        self.assertEqual(self._stats(pair, "pulls", "too_slow"), [(1, 0)] * 2)
        for stage in pair.stages:
            self.assertEqual(host_hit(stage.cache, self.SESSION), 16)

    def test_a_store_that_is_slow_on_one_stage_is_given_up_by_all(self):
        pair = self._pair()
        slow = pair.stages[1].extension.recall
        for pages in (4, 16, 16):
            slow._pull_time.landed(pages, 30.0)
        free = [stage.host.available_size() for stage in pair.stages]
        self._stored_then_returning(pair)
        self._decide(pair)
        self.assertEqual(self._stats(pair, "pulls", "too_slow"), [(0, 1)] * 2)
        for stage, was_free in zip(pair.stages, free):
            # Nothing was reserved or read, and the request computes its prompt.
            self.assertFalse(stage.extension.recall._pulls)
            self.assertEqual(stage.host.available_size(), was_free)
            self.assertEqual(host_hit(stage.cache, self.SESSION), 0)
        self.assertIn((0, ["rid-7"]), pair.popped)
        # The estimate that gave the recall up shrinks, where there is one:
        # no pull will come to correct it.
        self.assertAlmostEqual(slow._pull_time.seconds(16), 30.0 * self.decay)
        self.assertAlmostEqual(slow.stats["pull_fixed_ms"], 30000.0 * self.decay)
        self.assertIsNone(pair.stages[0].extension.recall._pull_time.seconds(16))

    def test_a_slow_spell_does_not_end_the_recalls(self):
        """Every recall given up shrinks the estimate, until one is begun."""
        pair = self._pair()
        recall = pair.stages[0].extension.recall
        recall._pull_time.landed(16, 3 * self.LIMIT_S)
        recall._limit_s[9] = self.LIMIT_S
        given_up = 0
        while recall.too_slow(9, 16, False):
            recall.skipped()
            given_up += 1
        self.assertEqual(given_up, 5)
        self.assertLess(recall.stats["pull_fixed_ms"], 1e3 * self.LIMIT_S)
        # Without a pull there is nothing to shrink.
        other = pair.stages[1].extension.recall
        other.skipped()
        self.assertIsNone(other._pull_time.parts)
        self.assertEqual(other.stats["pull_fixed_ms"], 0)

    def test_a_pull_that_takes_too_long_is_not_waited_for(self):
        """Begun for want of a reason not to: the request waits for it no
        longer than the pipeline would take, and its time counts from then."""
        pair = self._pair()
        self._stored_then_returning(pair)
        self._decide(pair)
        self.assertEqual(self._stats(pair, "pulls", "late"), [(0, 0)] * 2)
        self.now += self.LIMIT_S + 1.0
        pair.ring_step(2 * LAG + 4, ready={"rid-7"})
        self.assertEqual(self._stats(pair, "pulls", "late"), [(0, 1)] * 2)
        self.assertIn((0, ["rid-7"]), pair.popped)
        # The landing stays reserved until every stage's read settled.
        self.assertTrue(all(stage.extension.recall._pulls for stage in pair.stages))
        self._land(pair)
        for stage in pair.stages:
            recall = stage.extension.recall
            self.assertFalse(recall._pulls)
            self.assertAlmostEqual(recall._pull_time.seconds(16), self.LIMIT_S + 1.0)
            # The next offer of that size is not begun.
            recall._limit_s[9] = self.LIMIT_S
            self.assertTrue(recall.too_slow(9, 16, False))
            # One the pipeline needs longer for still is.
            recall._limit_s[9] = self.LIMIT_S + 2.0
            self.assertFalse(recall.too_slow(9, 16, False))

    def test_a_pull_whose_reads_never_started_says_nothing(self):
        """It is done the moment the decode answers, with nothing moved. After a
        recall given up, one such sample would shrink the whole history."""
        pair = self._pair()
        self._stored_then_returning(pair)
        before, asked = [], []
        for stage in pair.stages:
            recall = stage.extension.recall
            for pages in (4, 16, 16):
                recall._pull_time.landed(pages, 1.0)
            recall.skipped()
            before.append(recall._pull_time.seconds(16))
            recall._start_reads = lambda room, *_: asked.append(room)
        self._decide(pair)
        self.now += 0.005
        self._land(pair)
        self.assertEqual(len(asked), len(pair.stages))
        for stage, was in zip(pair.stages, before):
            recall = stage.extension.recall
            self.assertAlmostEqual(recall._pull_time.seconds(16), was)
            self.assertEqual(recall.stats["landed_max_ms"], 0)
            self.assertEqual(host_hit(stage.cache, self.SESSION), 0)

    def test_a_request_that_lacks_nothing_is_never_too_slow(self):
        pair = self._pair()
        recall = pair.stages[0].extension.recall
        recall._pull_time.landed(16, 30.0)
        recall._limit_s[9] = None
        self.assertFalse(recall.too_slow(9, 16, False))
        self.assertFalse(recall.too_slow(9, 16, True))

    def _traced(self, scenario):
        with (
            tpu_envs.SGLANG_PD_OFFLOAD_TRACE.override(True),
            self.assertLogs(self.LOGGER, "INFO") as logs,
        ):
            pair = self._pair()
            scenario(pair)
        self.assertIsNotNone(pair.stages[0].extension.recall._tracer)
        self.assertIsNone(pair.stages[1].extension.recall._tracer)
        by_name = {}
        for event in self._events(logs.output):
            by_name.setdefault(event["ev"], []).append(event)
        return by_name

    def test_the_trace_says_what_a_vote_rests_on_and_what_a_pull_took(self):
        def scenario(pair):
            self._stored_then_returning(pair)
            self._decide(pair)
            self.now += 0.25
            self._land(pair)

        by_name = self._traced(scenario)
        # Asked every slot, said once: nothing was expected of the first pull.
        (vote,) = by_name["recall_time"]
        self.assertEqual(
            vote,
            {
                "ev": "recall_time",
                "room": "7",
                "pages": "16",
                "started": "0",
                "seconds": "-",
                "limit": "2.0",
                "slow": "0",
                "fixed": "-",
                "page_ms": "-",
            },
        )
        (landed,) = by_name["recall_landed"]
        self.assertEqual(
            landed, {"ev": "recall_landed", "room": "7", "pages": "16", "took": "0.25"}
        )
        self.assertEqual(by_name["recall_decision"][0]["decision"], "pull")

    def test_the_trace_says_why_a_recall_was_given_up(self):
        def scenario(pair):
            for pages in (4, 16, 16):
                pair.stages[0].extension.recall._pull_time.landed(pages, 30.0)
            self._stored_then_returning(pair)
            self._decide(pair)

        by_name = self._traced(scenario)
        (vote,) = by_name["recall_time"]
        self.assertEqual(
            (vote["started"], vote["seconds"], vote["limit"], vote["slow"]),
            ("0", "30.0", "2.0", "1"),
        )
        self.assertEqual((vote["fixed"], vote["page_ms"]), ("30.0", "0.0"))
        self.assertEqual(by_name["recall_decision"][0]["decision"], "too_slow")
        self.assertNotIn("recall_landed", by_name)

    def test_the_trace_says_when_a_pull_took_too_long(self):
        def scenario(pair):
            self._stored_then_returning(pair)
            self._decide(pair)
            self.now += self.LIMIT_S + 1.0
            pair.ring_step(2 * LAG + 4, ready={"rid-7"})
            self._land(pair)

        by_name = self._traced(scenario)
        before, during = by_name["recall_time"]
        self.assertEqual((before["started"], before["slow"]), ("0", "0"))
        self.assertEqual(
            (during["started"], during["seconds"], during["limit"], during["slow"]),
            ("1", "3.0", "2.0", "1"),
        )
        self.assertEqual(by_name["recall_late"][0]["room"], "7")
        self.assertEqual(by_name["recall_landed"][0]["took"], "3.0")

    def test_a_departed_room_leaves_nothing_behind(self):
        with tpu_envs.SGLANG_PD_OFFLOAD_TRACE.override(True):
            pair = self._pair()
        recall = pair.stages[0].extension.recall
        recall._limit_s[9] = self.LIMIT_S
        with self.assertLogs(self.LOGGER, "INFO"):
            recall.too_slow(9, 16, False)
        self.assertIn(9, recall._traced_votes)
        recall.drop_departed([])
        self.assertEqual((recall._limit_s, recall._traced_votes), ({}, {}))


if __name__ == "__main__":
    unittest.main()
