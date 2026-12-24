"""How long a recall's pull takes on a stage, from that stage's recent pulls.

Why: a request waits for a recall only when its pull is expected to be faster
     than computing the prefix again (StageRecallOps.too_slow). The estimate
     was the last pull's seconds per page times the offered pages, and a
     pull's time is mostly not per page. Seen live on eight stages, 240 pulls
     of 12 to 5,000 pages each: 0.43 s a pull plus 0.21 ms a page fits the
     stages' landing times (R2 0.82; per page alone, 0.37), and single pulls
     of 122 pages took 0.4 to 1.0 s where single pulls of 2,858 took 0.5 to
     0.9 s. After a small pull the larger offers were judged too slow (23 in
     the last six minutes of that run) and eight prompts, 0.70M tokens, were
     computed again while the decode's store held them.
How: a fixed part plus a per-page part, fitted over the recent pulls by
     medians (Theil-Sen: the median slope over every two pulls of different
     sizes, then the median of what the slope leaves), so that one odd pull
     moves neither part, and neither is below zero. The per-page part counts
     up to the largest recent pull only: nothing was seen beyond it, a pull
     that turns out slow is bounded by its request's wait (too_slow once it
     started) and then counts here, and a recall given up wrongly computes
     its whole prefix.
     A recall given up lands nothing that could correct the estimate, so
     each one shrinks it, until a pull is begun again. That pull tells: as
     slow as the remembered ones, the estimate is whole again after the one
     wait; faster, the remembered ones shrink to it.

No torch and no transport here.
"""

from __future__ import annotations

from collections import deque
from itertools import combinations
from statistics import median

# Arbitrary: enough pulls that the medians pass over an odd one or two, few
# enough to follow a store that turns slow (live, a stage landed thirteen
# pulls a minute).
RECENT_PULLS = 8


class PullTime:
    """One stage's estimate, fed and asked on that stage alone."""

    def __init__(self) -> None:
        # (pages, seconds) of the last pulls that landed on this stage.
        self._pulls: deque[tuple[int, float]] = deque(maxlen=RECENT_PULLS)
        # (fixed seconds, seconds a page, pages of the largest of those
        # pulls); None until a pull landed.
        self._fit: tuple[float, float, int] | None = None
        # Below one while recalls are given up on the estimate: what is left
        # of it, until a pull lands and tells.
        self._doubt = 1.0

    def landed(self, pages: int, seconds: float) -> None:
        """A pull of ``pages`` took ``seconds`` from the ask to its last byte."""
        if self._doubt < 1.0:
            # The first pull since recalls were given up. Faster than the
            # remembered ones say, they are out of date: one pull is enough
            # to say so, and they shrink to it. If not, they stand.
            remembered = self._at(pages)
            if seconds < remembered:
                self._pulls = deque(
                    ((n, s * seconds / remembered) for n, s in self._pulls),
                    maxlen=RECENT_PULLS,
                )
            self._doubt = 1.0
        self._pulls.append((pages, seconds))
        slopes = [
            (later - earlier) / (more - fewer)
            for (fewer, earlier), (more, later) in combinations(self._pulls, 2)
            if more != fewer
        ]
        # Pulls of one size say nothing about a page, and noise can say less
        # than nothing: then a pull takes the same whatever its size.
        per_page = max(0.0, median(slopes)) if slopes else 0.0
        fixed = median(s - per_page * n for n, s in self._pulls)
        if fixed < 0.0:
            # No pull takes less than nothing: all of the time is by the page.
            fixed = 0.0
            per_page = median(s / n for n, s in self._pulls)
        self._fit = (fixed, per_page, max(n for n, _ in self._pulls))

    def shrink(self, factor: float) -> None:
        """A recall was given up on this estimate, so no pull will correct
        it: it shrinks, until one is begun and lands."""
        if self._fit is not None:
            self._doubt *= factor

    def _at(self, pages: int) -> float:
        fixed, per_page, largest = self._fit
        return fixed + per_page * min(pages, largest)

    @property
    def parts(self) -> tuple[float, float] | None:
        """(fixed seconds, seconds a page); None until a pull landed."""
        if self._fit is None:
            return None
        return self._doubt * self._fit[0], self._doubt * self._fit[1]

    def seconds(self, pages: int) -> float | None:
        """What a pull of ``pages`` is expected to take; None until a pull
        landed."""
        return None if self._fit is None else self._doubt * self._at(pages)
