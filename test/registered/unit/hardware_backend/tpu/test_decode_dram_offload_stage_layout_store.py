"""Decode-side index of the branches kept in prefill-stage layout
(sglang_tpu.disaggregation.decode_dram_offload.stage_layout_store): what a
decode holds of a pipeline-parallel prefill's pushed branches, what it offers
back, what it evicts, and that ranks applying the same calls hold the same
page ids."""

import importlib.util
import random
import sys
import unittest
from array import array
from collections import Counter
from pathlib import Path
from unittest.mock import patch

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


def _page_of(end, depth):
    """The page of the path that ends at ``end`` which is ``depth`` deep."""
    while end.depth > depth:
        end = end.parent
    return end


def _check(test, store, open_landings=()):
    """The index's books balance: every node holds one page, leaves are the
    childless nodes, and no page id is held twice. A window id is the window
    page of one page of one path, held by every window that covers that page
    and by no other. The windows of ``open_landings`` are reserved and not
    yet on a node."""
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
    # (the page a window ends with, its ids)
    windows = [(n, n.window) for n in nodes if n.window]
    for landing in open_landings:
        if landing.window:
            windows.append((landing.end, landing.window))
        for count, ids in landing.checkpoints:
            windows.append((_page_of(landing.end, count), ids))
    held, covers = Counter(), {}
    for end, ids in windows:
        test.assertEqual(len(ids), store.window_pages)
        test.assertEqual(len(ids), len(set(ids)))
        held.update(ids)
        first = max(0, end.depth - store.window_pages)
        # A branch shorter than a window fills only its first ids.
        for page, window_id in zip(range(first, end.depth), ids):
            covered = _page_of(end, page + 1)
            test.assertIs(covers.setdefault(window_id, covered), covered)
    test.assertEqual(dict(held), store._window_refs)
    test.assertEqual(len(held), store._windows.count - store._windows.free())
    for node in store._spares:
        test.assertIn(id(node), {id(n) for n in nodes})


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

    def test_a_prompt_is_hashed_once_for_all_that_is_asked_of_it(self):
        """The decode loop asks for every arriving prompt what the store holds
        of it, and with the trace on why: hashing a long prompt takes
        milliseconds, during which no step is launched."""
        store = StageLayoutStore(page_size=PAGE, pages=8)
        _land(store, "s", _tokens(1, 2))
        with patch.object(
            store_module, "_page_digests", wraps=store_module._page_digests
        ) as hashed:
            for prompt, held in (
                (array("q", _tokens(1, 2, 3)), 2),
                (array("q", _tokens(1, 9)), 1),
                (_tokens(1, 2), 2),
            ):
                hashed.reset_mock()
                self.assertEqual(store.match("s", prompt).num_pages, held)
                self.assertEqual(store.explain("s", prompt)["stored_pages"], held)
                hashed.assert_called_once()
                # The same tokens under another scope are another prompt.
                self.assertIsNone(store.match("other", prompt))
                self.assertEqual(hashed.call_count, 2)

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
        # The window after four pages shares the fourth with the one at the
        # end; every window page of the branch is read once.
        self.assertEqual(landing.checkpoints, [(2, [2, 3]), (4, [4, 0])])
        self.assertEqual(
            sorted(landing.window_reads), [(0, 2), (1, 3), (2, 4), (3, 0), (4, 1)]
        )
        _check(self, store, [landing])
        # Not offered before the reads settled.
        self.assertIsNone(store.match("s", _tokens(1, 2, 9)))
        store.commit(landing)
        _check(self, store)
        match = store.match("s", _tokens(1, 2, 9))
        self.assertEqual((match.pages, match.window), ([0, 1], [2, 3]))
        match = store.match("s", _tokens(1, 2, 3, 4, 9))
        self.assertEqual((match.pages, match.window), ([0, 1, 2, 3], [4, 0]))
        # The adjacent windows supply exactly pages 2 and 3 of the branch.
        hit = store.match("s", _tokens(1, 2, 3, 9))
        self.assertEqual((hit.pages, hit.window), ([0, 1, 2], [3, 4]))
        self.assertEqual(len(store.match("s", _tokens(1, 2, 3, 4, 5, 6)).pages), 5)

    def test_windows_inside_are_taken_only_from_free_ids_and_once(self):
        store = self._store(pages=8, windows=2)
        # One window id pair for the end, one left: the first inside window.
        # The second needs one more id than it shares with the end.
        landing = store.reserve(
            "s", _tokens(1, 2, 3, 4, 5), with_window=True, window_ends=[2, 4]
        )
        self.assertEqual(landing.checkpoints, [(2, [2, 3])])
        _check(self, store, [landing])
        store.commit(landing)
        self.assertEqual(store.stats["evicted_pages"], 0)
        _check(self, store)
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
        # Its window covers the second page too, which the first window
        # holds: that id is shared, and only the new page is read.
        self.assertEqual((longer.new_pages, longer.window), ([2], [1, 2]))
        self.assertEqual(longer.window_reads, [(2, 2)])
        self.assertEqual(store.match("s", _tokens(1, 2, 9)).window, [0, 1])
        self.assertEqual(store.match("s", _tokens(1, 2, 3)).window, [1, 2])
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
    those inside one resume stride the last is the one the store must keep.
    The others stay while window ids are idle and go first when ids are
    needed, before any page."""

    def _store(self, **kwargs):
        sizes = dict(
            page_size=PAGE, pages=16, window_pages=1, windows=4, resume_stride_pages=4
        )
        sizes.update(kwargs)
        return StageLayoutStore(**sizes)

    def _turns(self, store, pages, first=1):
        for count in pages:
            _land(store, "s", _tokens(*range(first, first + count)), with_window=True)

    def test_the_windows_of_earlier_turns_stay_while_ids_are_idle(self):
        store = self._store()
        for pages in range(1, 5):
            self._turns(store, [pages])
            self.assertEqual(store.used_windows, pages)
        self.assertEqual(store.stats["superseded_windows"], 0)
        # The next turn shares the prompt up to a page before its end: it
        # resumes where the turn before ended, not from nothing.
        self.assertEqual(store.match("s", _tokens(1, 2, 3, 9)).num_pages, 3)
        self.assertEqual(store.stats["resumed_at_spare"], 1)
        self.assertEqual(store.match("s", _tokens(1, 2, 3, 4, 5)).num_pages, 4)
        self.assertEqual(store.stats["resumed_at_spare"], 1)
        _check(self, store)

    def test_they_go_first_when_ids_are_needed_and_nothing_is_evicted(self):
        store = self._store()
        _land(store, "s", _tokens(50, 51), with_window=True)
        self._turns(store, [1, 2, 3])
        self.assertEqual(store.used_windows, 4)
        # Two more turns: the window of the earliest turn goes each time.
        self._turns(store, [4, 5])
        self.assertEqual(store.used_windows, 4)
        self.assertEqual(store.stats["superseded_windows"], 2)
        self.assertEqual(store.stats["evicted_pages"], 0)
        self.assertEqual(store.stats["evicted_windows"], 0)
        self.assertEqual(store.explain("s", _tokens(50, 51))["resumable_pages"], 2)
        # Left: the turn before the last of the first stride, that last one,
        # and the end.
        held = [
            store.explain("s", _tokens(*range(1, pages + 1), 9))["resumable_pages"]
            for pages in range(1, 6)
        ]
        self.assertEqual(held, [0, 0, 3, 4, 5])
        _check(self, store)

    def test_the_branch_used_longest_ago_gives_first(self):
        store = self._store()
        self._turns(store, [1, 2])
        self._turns(store, [1, 2], first=5)
        _land(store, "s", _tokens(9), with_window=True)
        self.assertEqual(store.stats["superseded_windows"], 1)
        self.assertEqual(store.explain("s", _tokens(1, 99))["resumable_pages"], 0)
        self.assertEqual(store.explain("s", _tokens(5, 99))["resumable_pages"], 1)
        _check(self, store)

    def test_without_a_stride_every_turn_keeps_its_window(self):
        store = self._store(resume_stride_pages=0)
        self._turns(store, range(1, 5))
        self.assertEqual(store.used_windows, 4)
        self.assertEqual(store.stats["superseded_windows"], 0)
        # None is spare: the fifth takes the end of the conversation itself.
        _land(store, "s", _tokens(9), with_window=True)
        self.assertEqual(store.stats["superseded_windows"], 0)
        self.assertEqual(store.stats["evicted_windows"], 1)

    def test_many_turns_no_longer_take_the_windows_of_other_branches(self):
        """Seen live: 272 windows held 71% of the pages, and a conversation of
        600K tokens lost its windows to the turns of the others."""
        for stride, kept in ((0, 0), (4, 2)):
            store = self._store(resume_stride_pages=stride)
            _land(
                store, "s", _tokens(*range(50, 58)), with_window=True, window_ends=[4]
            )
            self._turns(store, range(1, 5))
            held = store.explain("s", _tokens(*range(50, 58)))
            self.assertEqual(held["resumable_pages"], 4 * kept, stride)
            self.assertEqual(store.stats["evicted_pages"] == 0, stride > 0)

    def test_a_stride_keeps_its_last_window(self):
        store = self._store(windows=8, resume_stride_pages=2)
        self._turns(store, range(2, 6))
        # Depths 2 | 3, 4 | 5: the window after three pages is the spare one.
        self.assertEqual(store.used_windows, 4)
        self.assertEqual(store.match("s", _tokens(1, 2, 3, 9)).num_pages, 3)
        for other in range(60, 65):
            _land(store, "s", _tokens(other), with_window=True)
        self.assertEqual(store.used_windows, 8)
        self.assertEqual(store.stats["superseded_windows"], 1)
        self.assertEqual(store.stats["evicted_pages"], 0)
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
        # Ids are needed: the window where the two branches part is not
        # spare, so a branch goes instead.
        for other in (60, 61):
            _land(store, "s", _tokens(other), with_window=True)
        self.assertEqual(store.stats["superseded_windows"], 0)
        self.assertEqual(store.explain("s", _tokens(1, 2, 9))["resumable_pages"], 2)
        _check(self, store)

    def test_a_window_that_is_the_end_again_is_not_given_back(self):
        """The pages below a spare window are evicted: it is the last window
        of its branch again, and what a request resumes from."""
        store = self._store(pages=6, windows=2, resume_stride_pages=8)
        self._turns(store, [2, 5])
        # Room for two pages: the conversation's last three go, up to the
        # window of its first turn.
        _land(store, "s", _tokens(7, 8), with_window=True)
        self.assertEqual(store.explain("s", _tokens(1, 2, 3))["stored_pages"], 2)
        self.assertTrue(store.retain("s", _tokens(1, 2), with_window=True))
        # An id is needed: the other branch goes, not that window.
        _land(store, "s", _tokens(9), with_window=True)
        self.assertEqual(store.stats["superseded_windows"], 0)
        self.assertEqual(store.explain("s", _tokens(1, 2))["resumable_pages"], 2)
        self.assertEqual(store.explain("s", _tokens(7, 8))["stored_pages"], 0)
        _check(self, store)

    def test_a_window_an_offer_holds_stays_until_the_offer_ends(self):
        store = self._store(windows=2, resume_stride_pages=8)
        _land(store, "s", _tokens(1, 2), with_window=True)
        offered = store.match("s", _tokens(1, 2, 3))
        store.pin(offered)
        _land(store, "s", _tokens(1, 2, 3), with_window=True)
        self.assertEqual(store.used_windows, 2)
        # The next turn needs an id. The spare window is being read, and the
        # rest of the conversation is what the push extends.
        self.assertIsNone(store.reserve("s", _tokens(1, 2, 3, 4), with_window=True))
        self.assertEqual(store.stats["no_room"], 1)
        self.assertEqual(store.match("s", _tokens(1, 2, 9)).window, offered.window)
        store.unpin(offered)
        _land(store, "s", _tokens(1, 2, 3, 4), with_window=True)
        self.assertEqual(store.used_windows, 2)
        self.assertEqual(store.stats["superseded_windows"], 1)
        self.assertEqual(store.stats["evicted_pages"], 0)
        _check(self, store)

    def test_a_window_on_its_way_is_not_brought_twice(self):
        """A page inside a branch has no window, so a push at its length
        brings one. A second landing for it took other ids and then the place
        of the first's, which no page named any more (found by the randomized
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
            self._turns(store, [2, 3, 4, 5, 6])
            _land(store, "s", _tokens(8, 9), with_window=True)
        self.assertEqual(stores[0].stats["superseded_windows"], 2)
        ends = [store.match("s", _tokens(8, 9)).window for store in stores]
        self.assertEqual(ends[0], ends[1])

    def test_a_negative_stride_is_refused(self):
        with self.assertRaises(ValueError):
            self._store(resume_stride_pages=-1)


class TestARequestThatLeavesABranchBeforeItsEnd(unittest.TestCase):
    """The next turn of a conversation, or a sibling call from the same
    context, shares a stored branch up to a page or two before its end. It
    resumes at the last window above where it leaves, with the pages and the
    window of exactly that prefix."""

    WINDOW = 4

    def _store(self, **kwargs):
        sizes = dict(
            page_size=PAGE,
            pages=64,
            window_pages=self.WINDOW,
            windows=8,
            resume_stride_pages=16,
        )
        sizes.update(kwargs)
        return StageLayoutStore(**sizes)

    BRANCH = list(range(1, 15))

    def _sibling(self, shared):
        """A prompt that shares ``shared`` pages of the branch."""
        return _tokens(*self.BRANCH[:shared], 99, 98)

    def test_it_resumes_at_the_window_the_push_brought_inside(self):
        """One push, whole and new, with the window where the turn before
        ended, two windows above the end. That window is in the stride of
        the end, and was given back the moment the branch landed (seen live:
        15 requests found no window on a stored branch, 2.5M tokens)."""
        store = self._store()
        landing = _land(
            store, "s", _tokens(*self.BRANCH), with_window=True, window_ends=[6]
        )
        self.assertEqual(landing.window, [0, 1, 2, 3])
        self.assertEqual(landing.checkpoints, [(6, [4, 5, 6, 7])])
        self.assertEqual(
            landing.window_reads,
            [(10, 0), (11, 1), (12, 2), (13, 3), (2, 4), (3, 5), (4, 6), (5, 7)],
        )
        for shared in (13, 12, 6):
            match = store.match("s", self._sibling(shared))
            # The first six pages of the branch, and the window pages of
            # its third to sixth.
            self.assertEqual(match.pages, landing.new_pages[:6], shared)
            self.assertEqual(match.window, [4, 5, 6, 7], shared)
        self.assertEqual(store.stats["resumed_at_spare"], 3)
        # Above that window there is none.
        self.assertIsNone(store.match("s", self._sibling(5)))
        # The branch itself resumes at its end.
        match = store.match("s", _tokens(*self.BRANCH, 99))
        self.assertEqual((match.num_pages, match.window), (14, [0, 1, 2, 3]))
        _check(self, store)

    def test_it_resumes_at_the_turn_before_inside_the_last_window(self):
        """The turn before ended two pages above the end: its window and the
        one at the end overlap in two pages, which are stored once and read
        once (seen live: 8 requests, 1.2M tokens, with the window at the end
        alone)."""
        store = self._store()
        landing = store.reserve(
            "s", _tokens(*self.BRANCH), with_window=True, window_ends=[12]
        )
        self.assertEqual(landing.window, [0, 1, 2, 3])
        # Pages 8 to 11: the last two are the first two of the end's window.
        self.assertEqual(landing.checkpoints, [(12, [4, 5, 0, 1])])
        self.assertEqual(
            sorted(landing.window_reads),
            [(8, 4), (9, 5), (10, 0), (11, 1), (12, 2), (13, 3)],
        )
        _check(self, store, [landing])
        # Not before the reads settled.
        self.assertIsNone(store.match("s", self._sibling(13)))
        store.commit(landing)
        self.assertEqual(store._windows.count - store._windows.free(), 6)
        for shared, ids in ((13, [5, 0, 1, 2]), (12, [4, 5, 0, 1])):
            match = store.match("s", self._sibling(shared))
            self.assertEqual(match.pages, landing.new_pages[:shared], shared)
            self.assertEqual(match.window, ids, shared)
        self.assertEqual(store.stats["resumed_between_windows"], 1)
        self.assertIsNone(store.match("s", self._sibling(11)))
        _check(self, store)

    def test_window_join_uses_the_exact_page_slice_and_never_padding(self):
        # Assign unique page labels via the actual read plan, including
        # cases where the earlier window is shorter and owns unused ids.
        for width in range(1, 9):
            for depth in range(1, width + 3):
                for distance in range(2, width + 2):
                    n = depth + distance
                    store = self._store(pages=n, windows=2, window_pages=width)
                    slots = {}
                    for end in (depth, n):
                        slot = _land(store, "s", _tokens(*range(end)), with_window=True)
                        for i, window_id in slot.window_reads:
                            slots[window_id] = i
                    original = dict(store._window_refs)
                    for common in range(depth, n + 1):
                        prompt = _tokens(*range(common), 99)
                        # A one-page hole is enough to preclude the join.
                        expected = common if distance <= width or common == n else depth
                        hit = store.match("s", prompt)
                        self.assertEqual(hit.num_pages, expected)
                        self.assertEqual(hit.end.depth, expected)
                        self.assertEqual(
                            store.explain("s", prompt)["resumable_pages"], expected
                        )
                        self.assertEqual(
                            [slots[i] for i in hit.window],
                            list(range(max(0, expected - width), expected)),
                        )
                        self.assertEqual(hit.pages, list(range(expected)))
                        self.assertEqual(store._window_refs, original)
                        self.assertIsNone(store.match("other", prompt))
                    _check(self, store)

    def test_a_pending_or_failed_extension_cannot_supply_pages(self):
        store = self._store()
        _land(store, "s", _tokens(*self.BRANCH[:12]), with_window=True)
        slot = store.reserve("s", _tokens(*self.BRANCH), with_window=True)
        prompt = self._sibling(13)
        self.assertEqual(store.match("s", prompt).num_pages, 12)
        self.assertEqual(
            store.explain("s", prompt),
            dict(stored_pages=12, landing_pages=1, resumable_pages=12),
        )
        store.abort(slot)
        self.assertEqual(store.match("s", prompt).num_pages, 12)
        self.assertEqual(store.stats["resumed_between_windows"], 0)
        _check(self, store)

    def test_pending_window_on_stored_pages_cannot_supply_a_join(self):
        store = self._store()
        tokens = _tokens(*self.BRANCH)
        _land(store, "s", _tokens(*self.BRANCH[:12]), with_window=True)
        _land(store, "s", tokens)
        slot = store.reserve("s", tokens, with_window=True)
        self.assertTrue(slot.end.window_landing)
        prompt = self._sibling(13)
        self.assertEqual(store.match("s", prompt).num_pages, 12)
        self.assertEqual(store.explain("s", prompt)["stored_pages"], 13)
        store.commit(slot)
        self.assertEqual(store.match("s", prompt).num_pages, 13)
        _check(self, store)

    def test_a_join_pins_both_windows_until_the_last_reader_leaves(self):
        store = self._store(pages=14, windows=2)
        _land(store, "s", _tokens(*self.BRANCH), with_window=True, window_ends=[12])
        one, two = (store.match("s", self._sibling(13)) for _ in range(2))
        for hit in (one, two):
            store.pin(hit)
        before, after = one.window_sources
        for left, hit in ((2, one), (1, two)):
            self.assertEqual((before.window_pins, after.window_pins), (left, left))
            self.assertIsNone(store.reserve("s", _tokens(99), with_window=True))
            store._reclaim_spares(store._windows.count)
            self.assertEqual((hit.num_pages, hit.window), (13, [5, 0, 1, 2]))
            self.assertIsNotNone(before.window)
            self.assertIsNotNone(after.window)
            _check(self, store)
            store.unpin(hit)
        self.assertFalse(store.has_pins())
        self.assertEqual((before.window_pins, after.window_pins), (0, 0))
        self.assertIsNotNone(_land(store, "s", _tokens(99), with_window=True))
        _check(self, store)

    def test_a_fork_does_not_select_between_competing_later_windows(self):
        store = self._store()
        _land(store, "s", _tokens(*self.BRANCH), with_window=True, window_ends=[12])
        _land(store, "s", _tokens(*self.BRANCH[:13], 55), with_window=True)
        prompt = self._sibling(13)
        hit = store.match("s", prompt)
        self.assertEqual(hit.num_pages, 12)
        self.assertIsNone(hit.window_sources)
        self.assertEqual(store.explain("s", prompt)["resumable_pages"], 12)
        _check(self, store)

    def test_a_shared_window_page_stays_while_either_window_does(self):
        for gone in ("the end", "the window inside"):
            store = self._store(pages=16, windows=2)
            _land(store, "s", _tokens(*self.BRANCH), with_window=True, window_ends=[12])
            if gone == "the end":
                # Room for four pages: the branch's last two go, up to the
                # window inside it.
                _land(store, "s", _tokens(50, 51, 52, 53))
                self.assertEqual(store.stats["evicted_pages"], 2)
                match = store.match("s", self._sibling(13))
                self.assertEqual((match.num_pages, match.window), (12, [4, 5, 0, 1]))
                self.assertEqual(sorted(store._window_refs), [0, 1, 4, 5])
            else:
                # Ids for a window: the spare one goes, and frees only the
                # two pages the end's window does not cover.
                _land(store, "s", _tokens(50), with_window=True)
                self.assertEqual(store.stats["superseded_windows"], 1)
                self.assertEqual(store.stats["evicted_pages"], 0)
                self.assertIsNone(store.match("s", self._sibling(13)))
                match = store.match("s", _tokens(*self.BRANCH, 99))
                self.assertEqual((match.num_pages, match.window), (14, [0, 1, 2, 3]))
            _check(self, store)

    def test_a_failed_landing_gives_back_what_it_took_and_no_more(self):
        store = self._store()
        _land(store, "s", _tokens(*self.BRANCH[:12]), with_window=True)
        longer = store.reserve("s", _tokens(*self.BRANCH), with_window=True)
        # Pages 10 and 11 are in the stored window; only 12 and 13 are read.
        self.assertEqual(longer.window, [2, 3, 4, 5])
        self.assertEqual(longer.window_reads, [(12, 4), (13, 5)])
        _check(self, store, [longer])
        store.abort(longer)
        self.assertEqual(store.match("s", self._sibling(13)).window, [0, 1, 2, 3])
        self.assertEqual(sorted(store._window_refs), [0, 1, 2, 3])
        _check(self, store)

    def test_the_turn_before_stays_resumable_when_the_next_turn_lands(self):
        """Pushed turn by turn, as the tensor-parallel pairing stores a
        conversation: the window of every pushed length stays until the
        window pool needs the room."""
        store = self._store()
        _land(store, "s", _tokens(*self.BRANCH[:12]), with_window=True)
        _land(store, "s", _tokens(*self.BRANCH), with_window=True)
        match = store.match("s", self._sibling(13))
        self.assertEqual((match.num_pages, match.window), (13, [1, 2, 3, 4]))
        self.assertEqual(store.match("s", self._sibling(12)).window, [0, 1, 2, 3])
        self.assertEqual(store.stats["miss_no_window"], 0)
        _check(self, store)

    def test_such_a_window_never_costs_a_page_or_another_window(self):
        """Every id is in use and half of them hold spare windows. Three
        more branches land: the spare windows go, oldest branch first, and
        no page and no other window is evicted."""
        store = self._store(windows=4)
        first = list(range(20, 30))
        _land(store, "s", _tokens(*first), with_window=True, window_ends=[5])
        _land(store, "s", _tokens(*self.BRANCH), with_window=True, window_ends=[6])
        self.assertEqual(store._windows.free(), 0)
        _land(store, "s", _tokens(60, 61, 62, 63), with_window=True)
        self.assertEqual(store.stats["superseded_windows"], 1)
        self.assertEqual(store.explain("s", _tokens(*first[:9]))["resumable_pages"], 0)
        self.assertEqual(store.match("s", self._sibling(13)).num_pages, 6)
        _land(store, "s", _tokens(70, 71, 72, 73), with_window=True)
        self.assertEqual(store.stats["superseded_windows"], 2)
        self.assertEqual(
            (store.stats["evicted_pages"], store.stats["evicted_windows"]), (0, 0)
        )
        for branch in (first, self.BRANCH, [60, 61, 62, 63], [70, 71, 72, 73]):
            held = store.explain("s", _tokens(*branch))
            self.assertEqual(held["resumable_pages"], len(branch))
        # No spare window is left: now the branch used longest ago goes.
        _land(store, "s", _tokens(80, 81, 82, 83), with_window=True)
        self.assertEqual(store.stats["evicted_windows"], 1)
        _check(self, store)

    def test_a_window_inside_takes_the_place_of_a_spare_one_only(self):
        store = self._store(windows=3)
        _land(store, "s", _tokens(*self.BRANCH[:5]), with_window=True)
        _land(store, "s", _tokens(*self.BRANCH[:10]), with_window=True)
        other = list(range(30, 40))
        # One window of ids is free, for the end. The window inside takes
        # the place of the spare one of the other branch.
        landing = _land(store, "s", _tokens(*other), with_window=True, window_ends=[5])
        self.assertEqual(len(landing.checkpoints), 1)
        self.assertEqual(store.stats["superseded_windows"], 1)
        # No spare window is left that is not this branch's own: the next
        # one brings its window inside in vain, and evicts nothing for it.
        third = list(range(40, 50))
        landing = _land(store, "s", _tokens(*third), with_window=True, window_ends=[5])
        self.assertEqual(landing.checkpoints, [])
        self.assertEqual(store.stats["evicted_pages"], 0)
        _check(self, store)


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
        self.shared_ids = False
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
                ends = [e for e in (2, 3, 4) if rng.random() < 0.3]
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
                            tuple((c, tuple(ids)) for c, ids in g.checkpoints),
                            tuple(g.window_reads),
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
            self.shared_ids = (
                self.shared_ids or max(ranks[0]._window_refs.values(), default=1) > 1
            )
        self.assertEqual(len({tuple(sorted(r.counters().items())) for r in ranks}), 1)
        self.assertGreater(ranks[0].stats["evicted_pages"], 0)
        self.assertGreater(ranks[0].stats["landed"], 0)
        self.assertGreater(ranks[0].stats["handed_back"], 0)
        self.assertEqual(ranks[0].stats["superseded_windows"] > 0, stride > 0)
        self.assertEqual(ranks[0].stats["resumed_at_spare"] > 0, stride > 0)
        # Windows that overlap shared ids on the way.
        self.assertTrue(self.shared_ids)


if __name__ == "__main__":
    unittest.main()
