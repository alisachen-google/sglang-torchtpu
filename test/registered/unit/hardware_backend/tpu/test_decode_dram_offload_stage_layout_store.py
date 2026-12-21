"""Decode-side index of the branches kept in prefill-stage layout
(sglang_tpu.disaggregation.decode_dram_offload.stage_layout_store): what a
decode holds of a pipeline-parallel prefill's pushed branches, what it offers
back, what it evicts, and that ranks applying the same calls hold the same
page ids."""

import importlib.util
import random
import sys
import unittest
from pathlib import Path

try:
    from sglang.test.ci.ci_register import register_cpu_ci
except ImportError:  # run on its own, without the engine's dependencies

    def register_cpu_ci(**kwargs):
        pass


register_cpu_ci(est_time=3, suite="base-a-test-cpu")

# The module is transport- and torch-free; load it by path so the test also
# runs where the engine's dependencies are not installed.
_PATH = (
    Path(__file__).resolve().parents[5]
    / "sglang_tpu/disaggregation/decode_dram_offload/stage_layout_store.py"
)
_spec = importlib.util.spec_from_file_location("stage_layout_store", _PATH)
store_module = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = store_module
_spec.loader.exec_module(store_module)

StageLayoutStore = store_module.StageLayoutStore
StagePoolLayout = store_module.StagePoolLayout

PAGE = 4


def _tokens(*pages):
    """Whole pages; page ``p`` is PAGE tokens of value ``p``."""
    return [p for p in pages for _ in range(PAGE)]


def _land(store, scope, tokens, **kwargs):
    landing = store.reserve(scope, tokens, **kwargs)
    if landing is not None:
        store.commit(landing)
    return landing


def _check(test, store, open_landings=()):
    """The index's books balance: every node holds one page, leaves are the
    childless nodes, and no page id is held twice. The windows of
    ``open_landings`` are reserved and not yet on a node."""
    nodes, stack = [], [n for level in store._roots.values() for n in level.values()]
    while stack:
        node = stack.pop()
        nodes.append(node)
        stack.extend(node.children.values())
    ids = [n.page_id for n in nodes]
    test.assertEqual(len(ids), len(set(ids)))
    test.assertEqual(len(ids), store.used_pages)
    test.assertEqual(
        {id(n) for n in nodes if not n.children}, {id(n) for n in store._leaves}
    )
    window_ids = [i for n in nodes for i in (n.window or ())]
    window_ids += [i for landing in open_landings for i in (landing.window or ())]
    window_ids += [
        i for landing in open_landings for _, ids in landing.checkpoints for i in ids
    ]
    test.assertEqual(len(window_ids), len(set(window_ids)))
    if store.window_pages:
        test.assertEqual(len(window_ids), store.used_windows * store.window_pages)


class TestPlacementAndSizing(unittest.TestCase):
    def test_stages_spread_over_the_decode_ranks(self):
        """Eight stages on eight ranks: one each. On four ranks: two each. On
        sixteen: the first eight ranks hold one, the rest none."""
        for ranks in (1, 4, 8, 16):
            held = [store_module.hosted_stages(r, 8, ranks) for r in range(ranks)]
            self.assertEqual(sorted(s for h in held for s in h), list(range(8)))
            self.assertLessEqual(max(map(len, held)) - min(map(len, held)), 1)
        self.assertEqual(store_module.hosted_stages(3, 8, 4), [3, 7])

    def test_budget_buys_pages_and_windows(self):
        self.assertEqual(
            store_module.size_store(budget_bytes=1000, page_bytes=10), (100, 0)
        )
        # A branch is one window and four full pages per window page.
        pages, windows = store_module.size_store(
            budget_bytes=1000,
            page_bytes=10,
            window_page_bytes=5,
            window_pages=4,
        )
        self.assertEqual((pages, windows), (80, 5))
        self.assertLessEqual(pages * 10 + windows * 4 * 5, 1000)
        # Large window pages no longer starve the windows (Muse Spark's
        # layout: 2 MiB full pages, 5 MiB window pages, 16 pages a window).
        pages, windows = store_module.size_store(
            budget_bytes=4096, page_bytes=2, window_page_bytes=5, window_pages=16
        )
        self.assertEqual((pages, windows), (1216, 19))
        with self.assertRaises(ValueError):
            store_module.size_store(budget_bytes=1000, page_bytes=0)

    def test_fingerprint_names_the_layout(self):
        a = StagePoolLayout(0, 8, (("bfloat16", (256, 16, 128)),), 1 << 20)
        same = StagePoolLayout(0, 8, (("bfloat16", (256, 16, 128)),), 1 << 20)
        self.assertEqual(a.fingerprint(), same.fingerprint())
        self.assertGreaterEqual(a.fingerprint(), 0)
        for other in (
            StagePoolLayout(1, 8, a.tensors, a.page_bytes),
            StagePoolLayout(0, 4, a.tensors, a.page_bytes),
            StagePoolLayout(0, 8, (("bfloat16", (256, 8, 128)),), 1 << 19),
            StagePoolLayout(0, 8, a.tensors, a.page_bytes, window=True),
        ):
            self.assertNotEqual(a.fingerprint(), other.fingerprint())


class TestLandingAndRecall(unittest.TestCase):
    def test_a_landed_branch_is_offered_only_once_committed(self):
        store = StageLayoutStore(page_size=PAGE, pages=8)
        landing = store.reserve("s", _tokens(1, 2, 3))
        self.assertEqual((landing.first_new_page, landing.new_pages), (0, [0, 1, 2]))
        self.assertIsNone(store.match("s", _tokens(1, 2, 3, 4)))
        self.assertTrue(store.has_pins())
        store.commit(landing)
        self.assertFalse(store.has_pins())
        match = store.match("s", _tokens(1, 2, 3, 4) + [9])
        self.assertEqual(match.pages, [0, 1, 2])
        self.assertEqual(match.window, [])
        _check(self, store)

    def test_a_request_gets_the_longest_prefix_it_shares(self):
        store = StageLayoutStore(page_size=PAGE, pages=8)
        _land(store, "s", _tokens(1, 2, 3))
        self.assertEqual(store.match("s", _tokens(1, 2, 7)).pages, [0, 1])
        self.assertIsNone(store.match("s", _tokens(5, 2, 3)))
        self.assertIsNone(store.match("s", _tokens(1)[:-1]))
        # Another sampling scope shares nothing.
        self.assertIsNone(store.match("other", _tokens(1, 2, 3)))

    def test_a_longer_push_reads_only_the_pages_not_held(self):
        store = StageLayoutStore(page_size=PAGE, pages=8)
        _land(store, "s", _tokens(1, 2))
        longer = store.reserve("s", _tokens(1, 2, 3, 4))
        self.assertEqual((longer.first_new_page, longer.new_pages), (2, [2, 3]))
        store.commit(longer)
        fork = _land(store, "s", _tokens(1, 5))
        self.assertEqual((fork.first_new_page, fork.new_pages), (1, [4]))
        self.assertEqual(store.used_pages, 5)
        self.assertEqual(store.stats["reused_pages"], 3)
        # Nothing new: no landing, no page.
        self.assertIsNone(store.reserve("s", _tokens(1, 2, 3)))
        self.assertEqual(store.used_pages, 5)
        _check(self, store)

    def test_a_push_that_meets_a_landing_in_flight_is_declined(self):
        store = StageLayoutStore(page_size=PAGE, pages=8)
        first = store.reserve("s", _tokens(1, 2))
        self.assertIsNone(store.reserve("s", _tokens(1, 2, 3)))
        self.assertEqual(store.stats["busy"], 1)
        store.commit(first)
        self.assertIsNotNone(store.reserve("s", _tokens(1, 2, 3)))

    def test_a_failed_landing_gives_its_pages_back(self):
        store = StageLayoutStore(page_size=PAGE, pages=4, window_pages=1, windows=2)
        _land(store, "s", _tokens(1), with_window=True)
        landing = store.reserve("s", _tokens(1, 2, 3), with_window=True)
        self.assertEqual(landing.new_pages, [1, 2])
        store.abort(landing)
        self.assertEqual((store.used_pages, store.used_windows), (1, 1))
        self.assertFalse(store.has_pins())
        self.assertEqual(store.match("s", _tokens(1, 2, 3)).pages, [0])
        # The ids come back lowest first, as on a rank that never failed.
        again = store.reserve("s", _tokens(1, 2), with_window=True)
        self.assertEqual(again.new_pages, [1])
        _check(self, store, [again])

    def test_partial_pages_are_refused(self):
        store = StageLayoutStore(page_size=PAGE, pages=4)
        with self.assertRaises(ValueError):
            store.reserve("s", _tokens(1) + [2])
        with self.assertRaises(ValueError):
            store.reserve("s", [])
        with self.assertRaises(ValueError):
            store.reserve("s", _tokens(1), with_window=True)


class TestSlidingWindows(unittest.TestCase):
    def _store(self, **kwargs):
        sizes = dict(page_size=PAGE, pages=8, window_pages=2, windows=3)
        sizes.update(kwargs)
        return StageLayoutStore(**sizes)

    def test_a_branch_resumes_only_where_a_window_ends(self):
        store = self._store()
        landing = _land(store, "s", _tokens(1, 2, 3), with_window=True)
        self.assertEqual(landing.window, [0, 1])
        # A request that shares two pages has no window to resume from.
        self.assertIsNone(store.match("s", _tokens(1, 2, 9)))
        match = store.match("s", _tokens(1, 2, 3, 4))
        self.assertEqual((match.pages, match.window), ([0, 1, 2], [0, 1]))

    def test_windows_inside_a_branch_let_a_request_that_parts_from_it_resume(self):
        """A push can bring the windows that end inside its branch. A request
        that shares only the beginning resumes at the last of them it
        shares, where a branch with one window, at its end, gave nothing."""
        store = self._store(pages=8, windows=4)
        landing = store.reserve(
            "s", _tokens(1, 2, 3, 4, 5), with_window=True, window_ends=[2, 4]
        )
        self.assertEqual(landing.window, [0, 1])
        self.assertEqual(landing.checkpoints, [(2, [2, 3]), (4, [4, 5])])
        _check(self, store, [landing])
        # Not offered before the reads settled.
        self.assertIsNone(store.match("s", _tokens(1, 2, 9)))
        store.commit(landing)
        _check(self, store)
        match = store.match("s", _tokens(1, 2, 9))
        self.assertEqual((match.pages, match.window), ([0, 1], [2, 3]))
        match = store.match("s", _tokens(1, 2, 3, 4, 9))
        self.assertEqual((match.pages, match.window), ([0, 1, 2, 3], [4, 5]))
        # Between two windows: back to the one before.
        self.assertEqual(store.match("s", _tokens(1, 2, 3, 9)).pages, [0, 1])
        self.assertEqual(len(store.match("s", _tokens(1, 2, 3, 4, 5, 6)).pages), 5)

    def test_windows_inside_are_taken_only_from_free_ids_and_once(self):
        store = self._store(pages=8, windows=2)
        # One window id pair for the end, one left: the first inside window.
        landing = store.reserve(
            "s", _tokens(1, 2, 3, 4, 5), with_window=True, window_ends=[2, 4]
        )
        self.assertEqual(landing.checkpoints, [(2, [2, 3])])
        store.commit(landing)
        self.assertEqual(store.stats["evicted_pages"], 0)
        # A longer push of the branch brings no window the index has, and
        # ends before a window's worth of pages or past the branch are not
        # windows inside it.
        store = self._store(pages=8, windows=4)
        _land(store, "s", _tokens(1, 2, 3), with_window=True, window_ends=[2])
        longer = store.reserve(
            "s", _tokens(1, 2, 3, 4), with_window=True, window_ends=[1, 2, 4, 9]
        )
        self.assertEqual((longer.checkpoints, longer.new_pages), ([], [3]))
        store.commit(longer)
        _check(self, store)

    def test_a_failed_landing_gives_its_inside_windows_back(self):
        store = self._store(pages=8, windows=4)
        landing = store.reserve(
            "s", _tokens(1, 2, 3, 4), with_window=True, window_ends=[2]
        )
        self.assertEqual(store.used_windows, 2)
        store.abort(landing)
        self.assertEqual((store.used_windows, store.used_pages), (0, 0))
        again = _land(
            store, "s", _tokens(1, 2, 3, 4), with_window=True, window_ends=[2]
        )
        self.assertEqual(len(again.checkpoints), 1)
        _check(self, store)

    def test_eviction_stops_at_a_window_inside_the_branch(self):
        store = self._store(pages=4, windows=4)
        _land(store, "s", _tokens(1, 2, 3, 4), with_window=True, window_ends=[2])
        # Room for two pages of another branch: the end of the first goes,
        # its beginning stays resumable.
        _land(store, "s", _tokens(7, 8), with_window=True)
        self.assertEqual(store.match("s", _tokens(1, 2, 3, 4, 5)).pages, [0, 1])
        _check(self, store)

    def test_successive_lengths_each_keep_their_window(self):
        store = self._store()
        _land(store, "s", _tokens(1, 2), with_window=True)
        longer = _land(store, "s", _tokens(1, 2, 3), with_window=True)
        self.assertEqual((longer.new_pages, longer.window), ([2], [2, 3]))
        self.assertEqual(store.match("s", _tokens(1, 2, 9)).window, [0, 1])
        self.assertEqual(store.match("s", _tokens(1, 2, 3)).window, [2, 3])
        # Pushed again at a held length: nothing to read.
        self.assertIsNone(store.reserve("s", _tokens(1, 2), with_window=True))
        _check(self, store)

    def test_a_held_path_without_a_window_takes_one(self):
        store = self._store()
        _land(store, "s", _tokens(1, 2, 3), with_window=True)
        landing = store.reserve("s", _tokens(1, 2), with_window=True)
        self.assertEqual((landing.new_pages, landing.first_new_page), ([], 2))
        self.assertEqual(landing.window, [2, 3])
        store.commit(landing)
        self.assertEqual(store.match("s", _tokens(1, 2, 8)).pages, [0, 1])

    def test_eviction_leaves_no_path_that_cannot_be_resumed(self):
        store = self._store(pages=4, windows=2)
        _land(store, "s", _tokens(1, 2, 3), with_window=True)
        # Needs three pages: the old branch goes whole, not just its last page.
        landing = _land(store, "s", _tokens(5, 6, 7), with_window=True)
        self.assertIsNotNone(landing)
        self.assertEqual(store.used_pages, 3)
        self.assertEqual(store.stats["evicted_pages"], 3)
        self.assertEqual(store.stats["evicted_windows"], 1)
        self.assertIsNone(store.match("s", _tokens(1, 2, 3)))
        _check(self, store)

    def test_eviction_stops_at_a_shorter_length_with_its_own_window(self):
        store = self._store(pages=4, windows=3)
        _land(store, "s", _tokens(1, 2), with_window=True)
        _land(store, "s", _tokens(1, 2, 3, 4), with_window=True)
        self.assertIsNotNone(_land(store, "s", _tokens(7, 8), with_window=True))
        self.assertEqual(store.match("s", _tokens(1, 2, 3, 4)).pages, [0, 1])
        _check(self, store)

    def test_windows_alone_can_run_out(self):
        store = self._store(pages=8, windows=1)
        _land(store, "s", _tokens(1), with_window=True)
        self.assertIsNotNone(_land(store, "s", _tokens(2), with_window=True))
        self.assertIsNone(store.match("s", _tokens(1)))
        self.assertEqual(store.used_windows, 1)


class TestEviction(unittest.TestCase):
    def test_the_least_recently_used_branch_goes_first(self):
        store = StageLayoutStore(page_size=PAGE, pages=4)
        _land(store, "s", _tokens(1, 2))
        _land(store, "s", _tokens(3, 4))
        # Pushed again by the prefill: used after the other.
        self.assertTrue(store.retain("s", _tokens(1, 2)))
        _land(store, "s", _tokens(5, 6))
        self.assertIsNone(store.match("s", _tokens(3, 4)))
        self.assertEqual(store.match("s", _tokens(1, 2)).num_pages, 2)
        self.assertEqual(store.stats["evicted_pages"], 2)
        _check(self, store)

    def test_an_offered_prefix_is_not_evicted(self):
        store = StageLayoutStore(page_size=PAGE, pages=4)
        _land(store, "s", _tokens(1, 2))
        _land(store, "s", _tokens(3, 4))
        offered = store.match("s", _tokens(1, 2))
        store.pin(offered)
        store.match("s", _tokens(3, 4))
        # Room for two: the pinned branch is older but stays.
        self.assertIsNotNone(_land(store, "s", _tokens(5, 6)))
        self.assertEqual(store.match("s", _tokens(1, 2)).pages, offered.pages)
        # Everything left is pinned or new: a push for four pages is declined.
        store.pin(store.match("s", _tokens(5, 6)))
        self.assertIsNone(store.reserve("s", _tokens(7, 8)))
        self.assertEqual(store.stats["no_room"], 1)
        store.unpin(offered)
        self.assertIsNotNone(_land(store, "s", _tokens(7, 8)))
        with self.assertRaises(RuntimeError):
            store.unpin(offered)
        _check(self, store)

    def test_the_held_prefix_of_a_push_survives_its_own_room_making(self):
        store = StageLayoutStore(page_size=PAGE, pages=3)
        _land(store, "s", _tokens(1, 2))
        _land(store, "s", _tokens(9))
        store.match("s", _tokens(9))
        landing = store.reserve("s", _tokens(1, 2, 3))
        self.assertEqual((landing.first_new_page, len(landing.new_pages)), (2, 1))
        self.assertIsNone(store.match("s", _tokens(9)))

    def test_a_branch_larger_than_the_store_is_declined_and_evicts_nothing(self):
        store = StageLayoutStore(page_size=PAGE, pages=2)
        _land(store, "s", _tokens(1, 2))
        self.assertIsNone(store.reserve("s", _tokens(3, 4, 5)))
        self.assertEqual(store.stats["evicted_pages"], 0)
        self.assertEqual(store.match("s", _tokens(1, 2)).num_pages, 2)

    def test_clear_needs_an_idle_store(self):
        store = StageLayoutStore(page_size=PAGE, pages=4)
        landing = store.reserve("s", _tokens(1))
        with self.assertRaises(RuntimeError):
            store.clear()
        store.commit(landing)
        store.clear()
        self.assertEqual(store.used_pages, 0)
        self.assertEqual(store.reserve("s", _tokens(1)).new_pages, [0])


class TestTheStoreExtendsThePrefill(unittest.TestCase):
    """The store holds what the prefill dropped, not a copy of what it has."""

    def test_a_branch_a_request_took_back_goes_first(self):
        store = StageLayoutStore(page_size=PAGE, pages=4)
        _land(store, "s", _tokens(1, 2))
        _land(store, "s", _tokens(3, 4))
        # The next turn of the first branch: the prefill holds it from now on.
        self.assertEqual(store.match("s", _tokens(1, 2, 9)).num_pages, 2)
        self.assertEqual(store.stats["handed_back"], 1)
        _land(store, "s", _tokens(5, 6))
        # The older branch is the only copy of its tokens and stays.
        self.assertEqual(store.explain("s", _tokens(3, 4))["stored_pages"], 2)
        self.assertEqual(store.explain("s", _tokens(1, 2))["stored_pages"], 0)
        _check(self, store)

    def test_of_two_branches_taken_back_the_later_goes_first(self):
        store = StageLayoutStore(page_size=PAGE, pages=4)
        _land(store, "s", _tokens(1, 2))
        _land(store, "s", _tokens(3, 4))
        store.match("s", _tokens(1, 2, 9))
        store.match("s", _tokens(3, 4, 9))
        # The prefill keeps the later one longest: its copy is needed last.
        _land(store, "s", _tokens(5, 6))
        self.assertEqual(store.explain("s", _tokens(1, 2))["stored_pages"], 2)
        self.assertEqual(store.explain("s", _tokens(3, 4))["stored_pages"], 0)

    def test_it_stays_while_there_is_room(self):
        store = StageLayoutStore(page_size=PAGE, pages=8)
        _land(store, "s", _tokens(1, 2))
        store.match("s", _tokens(1, 2, 9))
        _land(store, "s", _tokens(3, 4))
        # The next push of the branch brings only its new end.
        longer = store.reserve("s", _tokens(1, 2, 9))
        self.assertEqual((longer.first_new_page, len(longer.new_pages)), (2, 1))
        self.assertEqual(store.stats["evicted_pages"], 0)

    def test_pushed_again_it_is_the_only_copy_again(self):
        for again in ("held", "longer"):
            pages = 4 if again == "held" else 5
            store = StageLayoutStore(page_size=PAGE, pages=pages)
            _land(store, "s", _tokens(1, 2))
            _land(store, "s", _tokens(3, 4))
            store.match("s", _tokens(1, 2, 9))
            if again == "held":
                # At the length the store has: nothing to read, used now.
                self.assertTrue(store.retain("s", _tokens(1, 2)))
            else:
                _land(store, "s", _tokens(1, 2, 9))
            _land(store, "s", _tokens(5, 6))
            self.assertEqual(
                store.explain("s", _tokens(1, 2))["stored_pages"], 2, again
            )
            self.assertEqual(
                store.explain("s", _tokens(3, 4))["stored_pages"], 0, again
            )
            _check(self, store)

    def test_a_request_that_parts_from_a_longer_branch_takes_nothing_back(self):
        store = StageLayoutStore(page_size=PAGE, pages=6)
        _land(store, "s", _tokens(5, 6))
        _land(store, "s", _tokens(1, 2, 3, 4))
        # The prefill gets pages 1 and 2; the rest is still only here.
        self.assertEqual(store.match("s", _tokens(1, 2, 9)).num_pages, 2)
        self.assertEqual(store.stats["handed_back"], 0)
        _land(store, "s", _tokens(7, 8))
        self.assertEqual(store.explain("s", _tokens(1, 2, 3, 4))["stored_pages"], 4)
        self.assertEqual(store.explain("s", _tokens(5, 6))["stored_pages"], 0)

    def test_another_branch_under_the_same_beginning_keeps_its_age(self):
        store = StageLayoutStore(page_size=PAGE, pages=5)
        _land(store, "s", _tokens(1, 2))
        _land(store, "s", _tokens(1, 3))
        _land(store, "s", _tokens(7, 8))
        store.match("s", _tokens(1, 3, 9))
        _land(store, "s", _tokens(5))
        # Only the end the request took back went; the shared page stays.
        self.assertEqual(store.explain("s", _tokens(1, 3))["stored_pages"], 1)
        self.assertEqual(store.explain("s", _tokens(1, 2))["stored_pages"], 2)
        self.assertEqual(store.explain("s", _tokens(7, 8))["stored_pages"], 2)

    def test_a_branch_without_a_window_is_taken_back_too(self):
        store = StageLayoutStore(page_size=PAGE, pages=4, window_pages=1, windows=4)
        _land(store, "s", _tokens(1, 2))
        _land(store, "s", _tokens(3, 4), with_window=True)
        # Nothing to resume from, so the prefill computes it and holds it.
        self.assertIsNone(store.match("s", _tokens(1, 2, 9)))
        self.assertEqual(store.stats["miss_no_window"], 1)
        _land(store, "s", _tokens(5, 6), with_window=True)
        self.assertEqual(store.explain("s", _tokens(3, 4))["stored_pages"], 2)
        self.assertEqual(store.explain("s", _tokens(1, 2))["stored_pages"], 0)

    def test_retain_says_whether_the_push_brings_nothing_new(self):
        store = StageLayoutStore(page_size=PAGE, pages=4, window_pages=1, windows=2)
        _land(store, "s", _tokens(1, 2))
        self.assertTrue(store.retain("s", _tokens(1, 2)))
        self.assertFalse(store.retain("s", _tokens(1, 2), with_window=True))
        self.assertFalse(store.retain("s", _tokens(1, 2, 3)))
        self.assertFalse(store.retain("other", _tokens(1, 2)))


class TestOneWindowAResumeStride(unittest.TestCase):
    """Every turn of a conversation is pushed with the window at its end; of
    those inside one resume stride the store keeps the last."""

    def _store(self, **kwargs):
        sizes = dict(
            page_size=PAGE, pages=16, window_pages=1, windows=4, resume_stride_pages=4
        )
        sizes.update(kwargs)
        return StageLayoutStore(**sizes)

    def test_the_next_turn_takes_the_place_of_the_window_before(self):
        store = self._store()
        for pages in range(1, 5):
            _land(store, "s", _tokens(*range(1, pages + 1)), with_window=True)
            self.assertEqual(store.used_windows, 1, pages)
        self.assertEqual(store.stats["superseded_windows"], 3)
        self.assertEqual(store.match("s", _tokens(1, 2, 3, 4, 5)).num_pages, 4)
        _check(self, store)

    def test_without_a_stride_every_turn_keeps_its_window(self):
        store = self._store(resume_stride_pages=0)
        for pages in range(1, 5):
            _land(store, "s", _tokens(*range(1, pages + 1)), with_window=True)
        self.assertEqual(store.used_windows, 4)
        self.assertEqual(store.stats["superseded_windows"], 0)

    def test_many_turns_no_longer_take_the_windows_of_other_branches(self):
        """Seen live: 272 windows held 71% of the pages, and a conversation of
        600K tokens lost its windows to the turns of the others."""
        for stride, kept in ((0, 0), (4, 2)):
            store = self._store(resume_stride_pages=stride)
            _land(
                store, "s", _tokens(*range(50, 58)), with_window=True, window_ends=[4]
            )
            for pages in range(1, 5):
                _land(store, "s", _tokens(*range(1, pages + 1)), with_window=True)
            held = store.explain("s", _tokens(*range(50, 58)))
            self.assertEqual(held["resumable_pages"], 4 * kept, stride)

    def test_a_stride_keeps_its_last_window(self):
        store = self._store(windows=8, resume_stride_pages=2)
        for pages in range(2, 6):
            _land(store, "s", _tokens(*range(1, pages + 1)), with_window=True)
        # Depths 2 | 3, 4 | 5: one window in each stride.
        self.assertEqual(store.used_windows, 3)
        # A request that parts inside a stride resumes at the stride before.
        self.assertEqual(store.match("s", _tokens(1, 2, 3, 9)).num_pages, 2)
        self.assertEqual(store.match("s", _tokens(1, 2, 3, 4, 9)).num_pages, 4)
        _check(self, store)

    def test_the_windows_a_push_brings_inside_stay(self):
        store = self._store(windows=8, resume_stride_pages=2)
        _land(
            store, "s", _tokens(*range(1, 8)), with_window=True, window_ends=[2, 4, 6]
        )
        self.assertEqual(store.used_windows, 4)
        self.assertEqual(store.stats["superseded_windows"], 0)

    def test_a_window_stays_where_paths_part(self):
        store = self._store(resume_stride_pages=8)
        _land(store, "s", _tokens(1, 2, 3), with_window=True)
        _land(store, "s", _tokens(1, 2), with_window=True)
        _land(store, "s", _tokens(1, 2, 7), with_window=True)
        self.assertEqual(store.used_windows, 3)
        self.assertEqual(store.match("s", _tokens(1, 2, 9)).num_pages, 2)

    def test_a_window_an_offer_holds_stays_until_the_offer_ends(self):
        store = self._store(resume_stride_pages=8)
        _land(store, "s", _tokens(1, 2), with_window=True)
        offered = store.match("s", _tokens(1, 2, 3))
        store.pin(offered)
        _land(store, "s", _tokens(1, 2, 3), with_window=True)
        self.assertEqual(store.used_windows, 2)
        self.assertEqual(store.match("s", _tokens(1, 2, 9)).window, offered.window)
        store.unpin(offered)
        _land(store, "s", _tokens(1, 2, 3, 4), with_window=True)
        self.assertEqual(store.used_windows, 1)
        _check(self, store)

    def test_a_window_on_its_way_is_not_brought_twice(self):
        """A superseded end has no window, so a push at its length brings one
        again. A second landing for it took other ids and then the place of
        the first's, which no page named any more (found by the randomized
        rank test: 10 window ids taken, 8 on pages)."""
        store = self._store()
        _land(store, "s", _tokens(1, 2, 3), with_window=True)
        first = store.reserve("s", _tokens(1, 2), with_window=True)
        self.assertEqual((first.new_pages, first.first_new_page), ([], 2))
        self.assertIsNone(store.reserve("s", _tokens(1, 2), with_window=True))
        self.assertEqual(store.stats["busy"], 1)
        # Nor as a window inside a longer branch.
        longer = store.reserve(
            "s", _tokens(1, 2, 3, 4, 5, 6), with_window=True, window_ends=[2]
        )
        self.assertEqual(longer.checkpoints, [])
        store.commit(first)
        store.commit(longer)
        _check(self, store)
        # An aborted one leaves the end free to be brought again.
        again = store.reserve("s", _tokens(1), with_window=True)
        store.abort(again)
        self.assertIsNotNone(store.reserve("s", _tokens(1), with_window=True))

    def test_ranks_give_back_the_same_window_ids(self):
        stores = [self._store(), self._store()]
        for store in stores:
            for pages in (2, 3, 4):
                _land(store, "s", _tokens(*range(1, pages + 1)), with_window=True)
            _land(store, "s", _tokens(8, 9), with_window=True)
        ends = [store.match("s", _tokens(8, 9)).window for store in stores]
        self.assertEqual(ends[0], ends[1])

    def test_a_negative_stride_is_refused(self):
        with self.assertRaises(ValueError):
            self._store(resume_stride_pages=-1)


class TestRanksHoldTheSameIndex(unittest.TestCase):
    def test_same_calls_give_same_page_ids(self):
        """Every decode rank applies the agreed landings, aborts and offers in
        the same order; the page ids must then be equal on all of them, since
        one id names a page in every stage pool."""
        for stride in (0, 2):
            with self.subTest(resume_stride_pages=stride):
                self._same_calls(stride)

    def _same_calls(self, stride):
        rng = random.Random(7)
        ranks = [
            StageLayoutStore(
                page_size=PAGE,
                pages=24,
                window_pages=2,
                windows=5,
                resume_stride_pages=stride,
            )
            for _ in range(3)
        ]
        open_landings, pinned = [], []
        for step in range(900):
            action = rng.random()
            scope = rng.choice(("a", "b"))
            tokens = _tokens(*(rng.randrange(3) for _ in range(rng.randrange(1, 6))))
            if action < 0.08:
                # A push of what the store may hold: every rank answers alike.
                held = {r.retain(scope, tokens, with_window=True) for r in ranks}
                self.assertEqual(len(held), 1, f"ranks diverged at step {step}")
            elif action < 0.45:
                ends = [2] if rng.random() < 0.3 else []
                got = [
                    r.reserve(scope, tokens, with_window=True, window_ends=ends)
                    for r in ranks
                ]
                shapes = {
                    (
                        None
                        if g is None
                        else (
                            g.first_new_page,
                            tuple(g.new_pages),
                            tuple(g.window or ()),
                        )
                    )
                    for g in got
                }
                self.assertEqual(len(shapes), 1, f"ranks diverged at step {step}")
                if got[0] is not None:
                    open_landings.append(got)
            elif action < 0.75 and open_landings:
                got = open_landings.pop(rng.randrange(len(open_landings)))
                ok = rng.random() < 0.8
                for rank, landing in zip(ranks, got):
                    (rank.commit if ok else rank.abort)(landing)
            elif action < 0.9:
                got = [r.match(scope, tokens) for r in ranks]
                shapes = {
                    None if g is None else (tuple(g.pages), tuple(g.window))
                    for g in got
                }
                self.assertEqual(len(shapes), 1, f"ranks diverged at step {step}")
                if got[0] is not None and rng.random() < 0.5:
                    for rank, match in zip(ranks, got):
                        rank.pin(match)
                    pinned.append(got)
            elif pinned:
                for rank, match in zip(ranks, pinned.pop(rng.randrange(len(pinned)))):
                    rank.unpin(match)
            for index, rank in enumerate(ranks):
                _check(self, rank, [got[index] for got in open_landings])
        self.assertEqual(len({tuple(sorted(r.counters().items())) for r in ranks}), 1)
        self.assertGreater(ranks[0].stats["evicted_pages"], 0)
        self.assertGreater(ranks[0].stats["landed"], 0)
        self.assertGreater(ranks[0].stats["handed_back"], 0)
        self.assertEqual(ranks[0].stats["superseded_windows"] > 0, stride > 0)


if __name__ == "__main__":
    unittest.main()
