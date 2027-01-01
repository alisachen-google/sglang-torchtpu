"""Decode-side store for the branches of a pipeline-parallel prefill.

Why: the offload moves whole host blocks between two pools with the same block
     layout. A pipeline stage's block holds every KV head of the stage's own
     layers; a tensor-parallel decode rank's block holds one head slice of
     every layer. Neither maps onto the other, so such a decode cannot keep a
     pushed branch in its own host pool, and it could not load it into HBM
     either.
How: the decode keeps one host-only pool per source stage, in that stage's
     layout, and never reads it itself: a page goes back to the stage it came
     from, block for block. Every pool has the same number of pages and one
     page id names the same page in all of them, so this index, which is all
     the ranks have to agree on, is the same on every decode rank whichever
     stages a rank hosts. The branches are outside the decode's radix cache:
     its own prefix match never counts them, and the prefill sends the decode
     the whole prompt as it does for any request.

A branch is stored as a path of pages, shared with the branches that begin the
same way. A hybrid sliding-window model resumes a branch only where a window
ends, so a window (its own pool, its own ids) hangs off the last page of each
pushed length. Two windows of a path that overlap share the ids of the pages
they both cover.

A request that leaves a branch between two committed windows can use their
pages up to the fork if they cover its own sliding window. Otherwise it
resumes at the last window above the fork. As on the tensor-parallel pairing,
a window that a later one in its resume stride supersedes stays
while window ids are idle, and is given back, least recently used first,
before anything is evicted for a window.

This module holds no transport and no torch; ``decide`` methods are
deterministic so that ranks applying the same calls hold the same state.
"""

from __future__ import annotations

import hashlib
import struct
import sys
from array import array
from dataclasses import dataclass, field
from typing import Callable, Dict, Hashable, Iterable, List, Optional, Sequence, Tuple

# Arbitrary: full pages the store holds per page of sliding window, i.e. a
# stored branch is taken to be this many windows long. A fixed share of the
# budget starved models whose window pages are large (seen live: 5 windows).
DEFAULT_PAGES_PER_WINDOW_PAGE = 4


def hosting_rank(stage: int, decode_ranks: int) -> int:
    """The decode rank that holds the pool of prefill stage ``stage``: stages
    spread over the ranks in order, so over the decode's hosts too."""
    return stage % decode_ranks


def hosted_stages(rank: int, stages: int, decode_ranks: int) -> List[int]:
    return [s for s in range(stages) if hosting_rank(s, decode_ranks) == rank]


@dataclass(frozen=True)
class StagePoolLayout:
    """The block layout of one host pool of one prefill stage: per tensor of a
    page, its dtype name and the shape of one page."""

    stage: int
    stages: int
    tensors: Tuple[Tuple[str, Tuple[int, ...]], ...]
    # Bytes of one page over all tensors.
    page_bytes: int
    window: bool = False

    def fingerprint(self) -> int:
        """A non-negative int64 naming the layout; a store holds one layout
        per pool and declines pages in any other."""
        text = repr(
            (self.stage, self.stages, self.tensors, self.page_bytes, self.window)
        )
        digest = hashlib.blake2b(text.encode(), digest_size=8).digest()
        return int.from_bytes(digest, "little") >> 1


def size_store(
    *,
    budget_bytes: int,
    page_bytes: int,
    window_page_bytes: int = 0,
    window_pages: int = 0,
    pages_per_window_page: int = DEFAULT_PAGES_PER_WINDOW_PAGE,
) -> Tuple[int, int]:
    """(pages, windows) a store of ``budget_bytes`` per decode rank holds.
    ``page_bytes`` and ``window_page_bytes`` are the bytes of one page over the
    stage pools of the rank that hosts the most, so every rank fits. With
    windows, the budget buys whole branches: one window and
    ``pages_per_window_page`` full pages per page of it."""
    if page_bytes <= 0:
        raise ValueError("a stage page has at least one byte")
    if not window_pages:
        return budget_bytes // page_bytes, 0
    branch_pages = pages_per_window_page * window_pages
    branch_bytes = window_pages * window_page_bytes + branch_pages * page_bytes
    windows = budget_bytes // branch_bytes
    return windows * branch_pages, windows


class _Ids:
    """Hands out the lowest free id, so equal histories give equal ids."""

    def __init__(self, count: int) -> None:
        self.count = count
        self._next = 0
        self._freed: List[int] = []

    def free(self) -> int:
        return self.count - self._next + len(self._freed)

    def take(self, n: int) -> List[int]:
        if n > self.free():
            raise ValueError(f"{n} ids wanted, {self.free()} free")
        self._freed.sort(reverse=True)
        out = [self._freed.pop() for _ in range(min(n, len(self._freed)))]
        fresh = n - len(out)
        out.extend(range(self._next, self._next + fresh))
        self._next += fresh
        return out

    def give(self, ids: Sequence[int]) -> None:
        self._freed.extend(ids)


@dataclass(eq=False)
class _Page:
    digest: bytes
    parent: Optional[_Page]
    page_id: int
    depth: int
    children: Dict[bytes, _Page] = field(default_factory=dict)
    # Ids of the window that ends with this page, in the window pool.
    window: Optional[List[int]] = None
    stamp: int = 0
    pins: int = 0
    # Offers that hold the window that ends with this page.
    window_pins: int = 0
    # Reserved for a landing whose reads have not settled: not offered.
    landing: bool = False
    # A landing in flight brings the window that ends with this page.
    window_landing: bool = False


@dataclass
class Landing:
    """Pages reserved for a pushed branch. ``new_pages`` receive the pushed
    pages from ``first_new_page`` on; the store already holds the ones before.
    ``window`` is the window at the branch's end, None if it is held or none
    came; a branch shorter than a window fills only the first ids of it."""

    end: _Page
    first_new_page: int
    new_pages: List[int]
    window: Optional[List[int]]
    _new_nodes: List[_Page] = field(default_factory=list)
    # Windows that end inside the branch, after so many pages each, with the
    # ids reserved for them: where a request that shares only the beginning
    # of the branch can resume.
    checkpoints: List[Tuple[int, List[int]]] = field(default_factory=list)
    _checkpoint_nodes: List[_Page] = field(default_factory=list)
    # (page of the branch counted from 0, id in the window pool) of every
    # window page the landing reads, each once: windows that overlap share
    # the ids of the pages they share, and a page that a stored window of the
    # path holds is not read again.
    window_reads: List[Tuple[int, int]] = field(default_factory=list)


@dataclass
class Match:
    """The stored prefix of a request: its page ids in path order and the
    window that ends with the last of them."""

    end: _Page
    pages: List[int]
    window: List[int]
    # For a window assembled at a fork, the two committed owners of its ids.
    window_sources: Optional[Tuple[_Page, _Page]] = None

    @property
    def num_pages(self) -> int:
        return len(self.pages)


def _root_digest(scope: Hashable) -> bytes:
    return hashlib.blake2b(repr(scope).encode(), digest_size=16).digest()


def _page_digests(
    scope: Hashable, tokens: Sequence[int], page_size: int
) -> List[bytes]:
    """One digest per whole page of ``tokens``, each chained to the pages
    before it, under ``scope`` (what else must be equal for KV to be reused)."""
    digest = _root_digest(scope)
    out = []
    # The pages as little-endian int64, packed once: a decode hashes every
    # request's prompt on every rank, and packing a million tokens page by
    # page took tens of milliseconds of its loop.
    packed = pack_tokens(tokens)
    page_bytes = 8 * page_size
    for start in range(0, len(packed) - page_bytes + 1, page_bytes):
        digest = hashlib.blake2b(
            digest + packed[start : start + page_bytes], digest_size=16
        ).digest()
        out.append(digest)
    return out


def pack_tokens(tokens: Sequence[int]) -> bytes:
    """``tokens`` as consecutive little-endian int64, what
    ``struct.pack("<Nq", *tokens)`` gives."""
    if sys.byteorder != "little":
        return struct.pack(f"<{len(tokens)}q", *tokens)
    if isinstance(tokens, array) and tokens.typecode == "q":
        return tokens.tobytes()
    return array("q", tokens).tobytes()


def unpack_tokens(data: bytes) -> array:
    """The tokens ``pack_tokens`` packed."""
    tokens = array("q")
    tokens.frombytes(data)
    if sys.byteorder != "little":
        tokens.byteswap()
    return tokens


class StageLayoutStore:
    """The index of the branches a decode keeps in stage-layout pools."""

    def __init__(
        self,
        *,
        page_size: int,
        pages: int,
        window_pages: int = 0,
        windows: int = 0,
        resume_stride_pages: int = 0,
    ) -> None:
        if page_size < 1 or pages < 0 or window_pages < 0 or windows < 0:
            raise ValueError("sizes of a stage-layout store are not negative")
        if resume_stride_pages < 0:
            raise ValueError(
                "the resume stride of a stage-layout store is not negative"
            )
        self.page_size = page_size
        self.window_pages = window_pages
        # Pages in which one window is enough to resume from: of the windows a
        # path holds inside one such stretch, only the last is kept. 0 keeps
        # every window. The prefill keeps its own windows by the same rule
        # (SGLANG_HICACHE_SWA_RESUME_STRIDE).
        self.resume_stride_pages = resume_stride_pages
        self._pages = _Ids(pages)
        self._windows = _Ids(windows * window_pages)
        # Windows that hold each window id in use: more than one where
        # windows of a path overlap.
        self._window_refs: Dict[int, int] = {}
        # Pages whose window a commit found superseded (_note_superseded):
        # what _reclaim_spares looks at.
        self._spares: set = set()
        self._roots: Dict[bytes, Dict[bytes, _Page]] = {}
        # Pages without children: where eviction starts.
        self._leaves: set = set()
        # (tokens, scope, page digests) of the last branch hashed.
        self._hashed: Optional[Tuple[Sequence[int], Hashable, List[bytes]]] = None
        # Paths pinned now, by an offer or a landing.
        self._open_pins = 0
        self._clock = 0
        # With a trace: called with every page about to be evicted.
        self.on_evict: Optional[Callable[[_Page], None]] = None
        self.stats = dict.fromkeys(
            (
                "landed",
                "landed_pages",
                "reused_pages",
                "evicted_pages",
                "evicted_windows",
                # Windows given back, when ids were needed, because a later
                # one on the same path ends in the same resume stride.
                "superseded_windows",
                # Requests that resumed at such a window while it was kept.
                "resumed_at_spare",
                "resumed_between_windows",
                # Offers: the prefill took the branch back, so the copy here
                # goes first when room is needed.
                "handed_back",
                "no_room",
                "busy",
                "aborted",
                # Requests matched, by what the store had for them. Together
                # with the evictions they say on which side a branch was lost.
                "matched",
                "miss_not_stored",
                "miss_no_window",
                "miss_landing",
            ),
            0,
        )

    # ----- sizes ---------------------------------------------------------------

    @property
    def capacity_pages(self) -> int:
        return self._pages.count

    @property
    def used_pages(self) -> int:
        return self._pages.count - self._pages.free()

    @property
    def used_windows(self) -> int:
        if not self.window_pages:
            return 0
        return (self._windows.count - self._windows.free()) // self.window_pages

    def counters(self) -> Dict[str, int]:
        """For the periodic ``[dram-offload]`` line."""
        return dict(
            self.stats,
            pages=self.capacity_pages,
            used_pages=self.used_pages,
            windows=(
                self._windows.count // self.window_pages if self.window_pages else 0
            ),
            used_windows=self.used_windows,
        )

    # ----- landing ---------------------------------------------------------------

    def reserve(
        self,
        scope: Hashable,
        tokens: Sequence[int],
        *,
        with_window: bool = False,
        window_ends: Sequence[int] = (),
    ) -> Optional[Landing]:
        """Reserve pages for a pushed branch of whole pages, evicting the
        least recently used branches for room. None, with nothing changed
        beyond what was given up for room, when the branch brings nothing
        new, when it meets a landing in flight, or when room cannot be made.

        ``window_ends``: page counts inside the branch at which the push also
        brings a window. Each is reserved while the page has none and window
        ids are free, or a superseded window can be given back for them;
        nothing is evicted for them."""
        if with_window and not self.window_pages:
            raise ValueError("this store holds no sliding windows")
        digests = self._digests_of(scope, tokens)
        if not digests or len(digests) * self.page_size != len(tokens):
            raise ValueError("a pushed branch is a positive number of whole pages")
        level = self._roots.setdefault(_root_digest(scope), {})
        path: List[_Page] = []
        for digest in digests:
            node = level.get(digest)
            if node is None:
                break
            if node.landing:
                self.stats["busy"] += 1
                return None
            path.append(node)
            level = node.children
        held = len(path)
        want_window = with_window and not (held == len(digests) and path[-1].window)
        if want_window and held == len(digests) and path[-1].window_landing:
            # A landing in flight brings this window: a second one would take
            # the place of the first's ids, which no page would name again.
            self.stats["busy"] += 1
            return None
        if held == len(digests) and not want_window:
            self._touch(path[-1])
            return None
        # The pages of the window at the end that a stored window of the path
        # holds are shared, and held from here on: the room made below is
        # then for the rest, and does not take them.
        shared = self._held_window_pages(path, len(digests), {}) if want_window else {}
        self._hold(shared.values())
        # The held prefix must survive the evictions that make room for the rest.
        for node in path:
            node.pins += 1
        try:
            roomy = self._make_room(
                len(digests) - held,
                self.window_pages - len(shared) if want_window else 0,
            )
        finally:
            for node in path:
                node.pins -= 1
        if not roomy:
            self._release(shared.values())
            self.stats["no_room"] += 1
            return None
        new_pages = self._pages.take(len(digests) - held)
        parent = path[-1] if path else None
        level = parent.children if parent else self._roots[_root_digest(scope)]
        new_nodes = []
        for digest, page_id in zip(digests[held:], new_pages):
            node = _Page(
                digest=digest,
                parent=parent,
                page_id=page_id,
                depth=(parent.depth if parent else 0) + 1,
                landing=True,
            )
            level[digest] = node
            self._leaves.discard(parent)
            self._leaves.add(node)
            new_nodes.append(node)
            parent, level = node, node.children
        end = parent
        # Pinned until the landing commits or aborts.
        self._pin(end)
        landing = Landing(
            end=end,
            first_new_page=held,
            new_pages=new_pages,
            window=None,
            _new_nodes=new_nodes,
        )
        # Page of the branch -> the window id this landing has for it.
        planned: Dict[int, int] = {}
        if want_window:
            end.window_landing = True
            landing.window = self._take_window(len(digests), shared, landing, planned)
        nodes = path + new_nodes
        for count in window_ends if with_window else ():
            if not self.window_pages <= count < len(nodes):
                continue
            node = nodes[count - 1]
            if node.window is not None or node.window_landing:
                continue
            shared = self._held_window_pages(nodes, count, planned)
            self._hold(shared.values())
            fresh = self.window_pages - len(shared)
            # Not from this path, which the landing pins: the push may bring
            # those again further on.
            self._reclaim_spares(fresh, pinned_too=False)
            if self._windows.free() < fresh:
                self._release(shared.values())
                continue
            node.window_landing = True
            landing.checkpoints.append(
                (count, self._take_window(count, shared, landing, planned))
            )
            landing._checkpoint_nodes.append(node)
        return landing

    def _window_pages_of(self, count: int) -> range:
        """The pages of a branch, counted from 0, that the window ending
        after ``count`` of them covers."""
        return range(max(0, count - self.window_pages), count)

    def _held_window_pages(
        self, nodes: Sequence[_Page], count: int, planned: Dict[int, int]
    ) -> Dict[int, int]:
        """Page of the branch -> window id, for the pages of the window that
        ends after ``count`` pages which a window of the path already holds:
        one a landing in progress takes (``planned``), or one stored on
        ``nodes``, the path's pages in order. A page of a path holds the same
        KV whichever window brought it, so the two windows share its id."""
        wanted = self._window_pages_of(count)
        held: Dict[int, int] = {}
        reach = min(len(nodes), count + self.window_pages - 1)
        for end in range(wanted.start + 1, reach + 1):
            window = nodes[end - 1].window
            if window is None:
                continue
            for page, window_id in zip(self._window_pages_of(end), window):
                if page in wanted:
                    held.setdefault(page, window_id)
        for page in wanted:
            if page in planned:
                held[page] = planned[page]
        return held

    def _take_window(
        self,
        count: int,
        shared: Dict[int, int],
        landing: Landing,
        planned: Dict[int, int],
    ) -> List[int]:
        """The ids of the window that ends after ``count`` pages: those of
        ``shared``, which the caller holds for it already, and fresh ones for
        the other pages, which the landing reads."""
        fresh = self._windows.take(self.window_pages - len(shared))
        self._hold(fresh)
        unused = iter(fresh)
        ids = []
        for page in self._window_pages_of(count):
            window_id = shared.get(page)
            if window_id is None:
                window_id = next(unused)
                landing.window_reads.append((page, window_id))
            planned[page] = window_id
            ids.append(window_id)
        # A branch shorter than a window: the ids it does not fill.
        ids.extend(unused)
        return ids

    def _hold(self, window_ids: Iterable[int]) -> None:
        for window_id in window_ids:
            self._window_refs[window_id] = self._window_refs.get(window_id, 0) + 1

    def _release(self, window_ids: Iterable[int]) -> None:
        """One window less holds each id; an id no window holds is free."""
        for window_id in window_ids:
            left = self._window_refs[window_id] - 1
            if left:
                self._window_refs[window_id] = left
            else:
                del self._window_refs[window_id]
                self._windows.give([window_id])

    def _digests_of(self, scope: Hashable, tokens: Sequence[int]) -> List[bytes]:
        """``_page_digests``, kept for the last tokens asked about, which the
        caller does not change meanwhile: admitting a push asks whether the
        store holds it and then reserves it, and an offer is matched and, with
        the trace on, explained."""
        if self._hashed is None or self._hashed[0] is not tokens:
            self._hashed = (
                tokens,
                scope,
                _page_digests(scope, tokens, self.page_size),
            )
        elif self._hashed[1] != scope:
            return _page_digests(scope, tokens, self.page_size)
        return self._hashed[2]

    def holds(
        self, scope: Hashable, tokens: Sequence[int], *, with_window: bool = False
    ) -> bool:
        """Whether a push of this branch would bring nothing new."""
        level = self._roots.get(_root_digest(scope), {})
        node = None
        for digest in self._digests_of(scope, tokens):
            node = level.get(digest)
            if node is None or node.landing:
                return False
            level = node.children
        return node is not None and (not with_window or node.window is not None)

    def retain(
        self, scope: Hashable, tokens: Sequence[int], *, with_window: bool = False
    ) -> bool:
        """``holds`` for a push the prefill sent: the prefill is about to drop
        the branch, so the copy here is the only one from now on and counts
        as just used, whatever an earlier offer made of it."""
        level = self._roots.get(_root_digest(scope), {})
        node = None
        for digest in self._digests_of(scope, tokens):
            node = level.get(digest)
            if node is None or node.landing:
                return False
            level = node.children
        if node is None or (with_window and node.window is None):
            return False
        self._touch(node)
        return True

    def commit(self, landing: Landing) -> None:
        """The landing's reads settled on every rank: its pages are offered."""
        for node in landing._new_nodes:
            node.landing = False
        if landing.window is not None:
            landing.end.window, landing.end.window_landing = landing.window, False
        for node, (_, ids) in zip(landing._checkpoint_nodes, landing.checkpoints):
            node.window, node.window_landing = ids, False
        self._unpin(landing.end)
        self._touch(landing.end)
        self._note_superseded(landing.end)
        self.stats["landed"] += 1
        self.stats["landed_pages"] += len(landing.new_pages)
        self.stats["reused_pages"] += landing.first_new_page

    def abort(self, landing: Landing) -> None:
        """A read failed on some rank: give the reserved pages back."""
        self._unpin(landing.end)
        if landing.window is not None:
            landing.end.window_landing = False
        for node, (_, ids) in zip(landing._checkpoint_nodes, landing.checkpoints):
            node.window_landing = False
            self._release(ids)
        for node in reversed(landing._new_nodes):
            self._drop(node)
        if landing.window is not None:
            self._release(landing.window)
        self.stats["aborted"] += 1

    # ----- recall ----------------------------------------------------------------

    def _resume_at(
        self, end: _Page
    ) -> Tuple[Optional[_Page], Optional[Tuple[_Page, _Page]]]:
        """Use only committed windows. A fork can fall between two that
        leave no gap: take the earlier window up to its end, then the later
        one's pages up to the fork. Never search alternate children or
        use any page after the fork.
        """
        if not self.window_pages or end.window is not None:
            return end, None
        before = end.parent
        while before is not None and before.window is None:
            before = before.parent
        if before is not None:
            after = end
            while (
                after.depth < before.depth + self.window_pages
                and len(after.children) == 1
            ):
                (after,) = after.children.values()
                if after.landing:
                    break
                if after.window is not None:
                    return end, (before, after)
        return before, None

    def _resume_ids(
        self, end: _Page, sources: Optional[Tuple[_Page, _Page]]
    ) -> List[int]:
        if sources is None:
            # Short branches fill just the first ids.
            return (end.window or [])[: end.depth]
        before, after = sources
        assert before.window is not None and after.window is not None
        first = self._window_pages_of(end.depth).start
        left = self._window_pages_of(before.depth).start
        right = self._window_pages_of(after.depth).start
        return (
            before.window[first - left : before.depth - left]
            + after.window[before.depth - right : end.depth - right]
        )

    def match(self, scope: Hashable, tokens: Sequence[int]) -> Optional[Match]:
        """The longest stored prefix of ``tokens`` a prefill can resume from:
        with windows, include a fully covered fork between two checkpoints."""
        level = self._roots.get(_root_digest(scope), {})
        path: List[_Page] = []
        node = None
        for digest in self._digests_of(scope, tokens):
            node = level.get(digest)
            if node is None or node.landing:
                break
            path.append(node)
            level = node.children
        landing = node is not None and node.landing
        stored = bool(path)
        # The request's prompt holds a stored branch to its end: the prefill
        # has all of it once the request ran, offered or not.
        whole = path[-1] if path and not path[-1].children else None
        sources = None
        if path and self.window_pages and path[-1].window is None:
            end, sources = self._resume_at(path[-1])
            del path[end.depth if end is not None else 0 :]
            if sources is not None:
                self.stats["resumed_between_windows"] += 1
        self.stats["matched"] += bool(path)
        if path and path[-1] in self._spares and self._superseded(path[-1]):
            self.stats["resumed_at_spare"] += 1
        if whole is not None:
            self._hand_back(whole)
        elif path:
            # It parts from a longer branch, whose rest stays the only copy.
            self._touch(path[-1])
        if not path:
            self.stats[
                (
                    "miss_no_window"
                    if stored
                    else "miss_landing"
                    if landing
                    else "miss_not_stored"
                )
            ] += 1
            return None
        return Match(
            end=path[-1],
            pages=[node.page_id for node in path],
            window=self._resume_ids(path[-1], sources),
            window_sources=sources,
        )

    def explain(self, scope: Hashable, tokens: Sequence[int]) -> Dict[str, int]:
        """For the trace, changing nothing: how many leading pages of
        ``tokens`` are stored, how many more are landing, and the longest
        prefix we can offer, including a fully covered fork."""
        level = self._roots.get(_root_digest(scope), {})
        stored = landing = 0
        end = None
        for digest in self._digests_of(scope, tokens):
            node = level.get(digest)
            if node is None:
                break
            if node.landing or landing:
                landing += 1
            else:
                stored += 1
                end = node
            level = node.children
        if end is not None:
            end, _ = self._resume_at(end)
        return dict(
            stored_pages=stored,
            landing_pages=landing,
            resumable_pages=end.depth if end else 0,
        )

    def pin(self, match: Match) -> None:
        """Keep an offered prefix until ``unpin``: a prefill may be reading it."""
        # Pin once through the last source to prevent leaf eviction. Both
        # sources need window pins since spare reclaim may ignore path pins.
        owners = match.window_sources or (match.end,)
        self._pin(owners[-1])
        for owner in owners:
            owner.window_pins += 1

    def unpin(self, match: Match) -> None:
        owners = match.window_sources or (match.end,)
        self._unpin(owners[-1])
        for owner in owners:
            owner.window_pins -= 1

    def has_pins(self) -> bool:
        return self._open_pins > 0

    def clear(self) -> None:
        """Forget every branch; only with nothing pinned or landing."""
        if self.has_pins():
            raise RuntimeError("stage-layout pages are pinned; the engine is not idle")
        self._roots.clear()
        self._leaves.clear()
        self._pages = _Ids(self._pages.count)
        self._windows = _Ids(self._windows.count)
        self._window_refs.clear()
        self._spares.clear()

    # ----- internals -------------------------------------------------------------

    def _pin(self, node: Optional[_Page]) -> None:
        self._open_pins += 1
        while node is not None:
            node.pins += 1
            node = node.parent

    def _unpin(self, node: Optional[_Page]) -> None:
        self._open_pins -= 1
        while node is not None:
            if node.pins < 1:
                raise RuntimeError("stage-layout page unpinned more often than pinned")
            node.pins -= 1
            node = node.parent

    def _touch(self, node: Optional[_Page]) -> None:
        self._clock += 1
        while node is not None:
            node.stamp = self._clock
            node = node.parent

    def _hand_back(self, leaf: _Page) -> None:
        """A request takes the branch that ends at ``leaf`` back to the
        prefill, which holds it from then on (it had it, pulls it or computes
        it) and pushes it again before it drops it. The store extends the
        prefill's host RAM and is not a copy of it: when room is needed, what
        the prefill holds goes first, the branch taken back last before any
        other, since the prefill keeps that one longest. The pages stay until
        then, so that the next push of the branch brings only its new end.
        Up to where another branch shares the path, which keeps its own age;
        ``retain`` and ``commit`` make the branch the only copy again."""
        self.stats["handed_back"] += 1
        self._clock += 1
        node = leaf
        while node is not None and len(node.children) <= 1:
            node.stamp = -self._clock
            node = node.parent

    def _note_superseded(self, end: _Page) -> None:
        """Note the windows on the path to ``end`` that a later window in the
        same resume stride supersedes. A request that follows the path
        resumes at its end; one that leaves it earlier resumes at the last
        window above where it leaves. Every turn of a conversation is pushed
        with the window at its end, a few pages below the one before: kept
        for good, those windows filled the pool with a fraction of its pages
        used (seen live), and given back at once, a request that left a
        branch a page or two before its end found no window on all of it and
        computed the whole prompt again (seen live: 23 requests, 3.7M
        tokens). So they stay while window ids are idle and go first, before
        any page, when ids are needed (_reclaim_spares). A window stays where
        paths part."""
        stride = self.resume_stride_pages
        if not stride or not self.window_pages:
            return
        if end.window is not None and self._superseded(end):
            # The branch ends inside a longer one.
            self._spares.add(end)
        later = None
        node = end
        while node is not None:
            if node.window is not None:
                index = (node.depth - 1) // stride
                if later == index and len(node.children) == 1:
                    self._spares.add(node)
                else:
                    later = index
            node = node.parent

    def _superseded(self, node: _Page) -> bool:
        """Whether a window ends further down the path of ``node``, in the
        same resume stride and with no other path parting on the way."""
        stride = self.resume_stride_pages
        index = (node.depth - 1) // stride
        while len(node.children) == 1:
            (node,) = node.children.values()
            if (node.depth - 1) // stride != index:
                return False
            if node.window is not None:
                return True
        return False

    def _reclaim_spares(self, window_ids: int, *, pinned_too: bool = True) -> None:
        """Give back superseded windows until ``window_ids`` ids are free or
        none is left: of the branch used longest ago first and, of one
        branch, the one furthest from its end first. Their pages stay. A
        window an offer holds stays too, and so does one that is no longer
        superseded, because the window below it went. A pin keeps a path's
        pages, not these windows; without ``pinned_too`` it keeps them too."""
        while self._windows.free() < window_ids:
            spares = [
                node
                for node in self._spares
                if not node.window_pins and (pinned_too or not node.pins)
            ]
            if not spares:
                return
            node = min(spares, key=lambda n: (n.stamp, n.depth, n.digest))
            self._spares.discard(node)
            if node.window is None or not self._superseded(node):
                continue
            self._release(node.window)
            node.window = None
            self.stats["superseded_windows"] += 1

    def _drop(self, node: _Page) -> None:
        level = node.parent.children if node.parent else self._root_level(node)
        del level[node.digest]
        self._leaves.discard(node)
        if node.parent is not None and not node.parent.children:
            self._leaves.add(node.parent)
        self._pages.give([node.page_id])
        self._spares.discard(node)
        if node.window is not None:
            self._release(node.window)
            node.window = None

    def _root_level(self, node: _Page) -> Dict[bytes, _Page]:
        for level in self._roots.values():
            if level.get(node.digest) is node:
                return level
        raise RuntimeError("stage-layout page is in no tree")

    def _make_room(self, pages: int, window_ids: int) -> bool:
        """Evict least recently used unpinned leaves until ``pages`` pages
        are free, then free ``window_ids`` window ids: superseded windows
        first, whose pages stay, then leaves that hold a window."""
        if pages > self._pages.count or window_ids > self._windows.count:
            return False
        while self._pages.free() < pages:
            if not self._evict_leaf():
                return False
        self._reclaim_spares(window_ids)
        while self._windows.free() < window_ids:
            # Only windows are short: a leaf without one frees none.
            if not self._evict_leaf(with_window=True):
                return False
        return True

    def _evict_leaf(self, *, with_window: bool = False) -> bool:
        """Evict the least recently used unpinned leaf (``with_window``: of
        those that hold a window), and the pages above it up to the next
        window: with windows, a leaf left without one cannot be resumed from
        and goes too. False when there is none."""
        leaves = [
            node
            for node in self._leaves
            if not node.pins
            and not node.landing
            and (not with_window or node.window is not None)
        ]
        if not leaves:
            return False
        node = min(leaves, key=lambda n: (n.stamp, n.depth, n.digest))
        while True:
            parent = node.parent
            self.stats["evicted_pages"] += 1
            self.stats["evicted_windows"] += node.window is not None
            if self.on_evict is not None:
                self.on_evict(node)
            self._drop(node)
            if (
                not self.window_pages
                or parent is None
                or parent.children
                or parent.pins
                or parent.landing
                or parent.window is not None
            ):
                return True
            node = parent
