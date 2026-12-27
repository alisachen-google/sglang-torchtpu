from __future__ import annotations

from typing import TYPE_CHECKING, Callable, List, Optional, Sequence

from sglang.srt.mem_cache.common import match_kv_cache
from sglang.srt.utils.common import ceil_div

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache


class PrefillChunkSharer:
    """Lets waiting requests share a prefill pass with a prompt prefilled in
    chunks. The chunk is capped to leave room for the requests whose uncached
    prefill fits, in queue order, passing over longer ones; the chunked prompt
    keeps at least `min_tokens` of each pass."""

    def __init__(
        self,
        *,
        min_tokens: int,
        tree_cache: BasePrefixCache,
        prefill_work: Callable[[Req], int],
        scan_limit: int,
    ):
        self._min_tokens = min_tokens
        self._tree_cache = tree_cache
        self._prefill_work = prefill_work
        self._scan_limit = scan_limit

    def chunk_limit(
        self,
        *,
        chunked_req: Req,
        waiting_queue: List[Req],
        budget: int,
        page_size: int,
        prefix_matched: bool,
    ) -> Optional[int]:
        """Cap for the continuing chunk this pass, or None to leave it uncapped."""
        candidates = list(waiting_queue)[: self._scan_limit]
        if not prefix_matched:
            # Fit is judged by uncached length. Head last, as in SchedulePolicy's
            # _touch_waiting_prefixes, so LRU evicts in reverse queue order.
            for req in reversed(candidates):
                match_kv_cache(req, self._tree_cache)
        keep = ceil_div(self._min_tokens, page_size) * page_size
        remaining = len(chunked_req.full_untruncated_fill_ids) - chunked_req.prefix_len
        reserved = 0
        # Queue order, passing over a request that is not shorter than the
        # chunked prompt's rest or does not fit; it waits for a later pass.
        for req in candidates:
            work = self._prefill_work(req)
            charge = ceil_div(work, page_size) * page_size
            if work < remaining and reserved + charge <= budget - keep:
                reserved += charge
        if not reserved:
            return None
        return (budget - reserved) // page_size * page_size

    def limit_for_admitted(
        self,
        *,
        chunked_req: Req,
        waiting_queue: List[Req],
        budget: int,
        page_size: int,
        prefix_matched: bool,
        admitted: Callable[[Sequence[Req], int], int],
    ) -> Optional[int]:
        """`chunk_limit`, cut only for requests that memory admits as well.

        ``admitted(reqs, chunk)`` is how many of ``reqs`` it admits, tried in
        order beside ``chunk`` tokens of the chunked prompt. The first one it
        refuses ends the pass, so room left for it, and for those behind it, goes
        unused while the prompt advances by the little it kept."""
        while True:
            limit = self.chunk_limit(
                chunked_req=chunked_req,
                waiting_queue=waiting_queue,
                budget=budget,
                page_size=page_size,
                prefix_matched=prefix_matched,
            )
            if limit is None:
                return None
            joiners = self._joiners(waiting_queue, budget - limit, page_size)
            count = admitted(joiners, limit)
            if count == len(joiners):
                return limit
            # Matched by now, and fewer every time.
            waiting_queue, prefix_matched = joiners[:count], True

    def _joiners(self, waiting_queue: List[Req], room: int, page_size: int):
        """The requests the pass tries beside the chunk, as admission walks the
        queue: each takes its pages of ``room``, and one that `can_join` turns
        down is passed over."""
        joiners = []
        for req in list(waiting_queue)[: self._scan_limit]:
            if self.can_join(req=req, rem_chunk_tokens=room):
                joiners.append(req)
                room -= ceil_div(self._prefill_work(req), page_size) * page_size
        return joiners

    def can_join(self, *, req: Req, rem_chunk_tokens: Optional[int]) -> bool:
        """Whether req may join a pass beside the continuing chunk: only when its
        uncached prefill fits what the pass has left, so a longer request keeps
        its queue place."""
        return rem_chunk_tokens is None or self._prefill_work(req) <= rem_chunk_tokens
