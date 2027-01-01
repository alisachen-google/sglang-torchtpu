import unittest
import weakref
from array import array
from types import SimpleNamespace

import torch

from sglang.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams
from sglang.srt.mem_cache.common import touch_waiting_prefix
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestRadixLookupViews(unittest.TestCase):
    def test_alignment_matches_materialized_keys(self):
        tokens = array("q", range(19))
        for bigram in (False, True):
            for limit in (None, *range(22)):
                key = RadixKey(tokens, "adapter", bigram, limit, "tenant")
                for page in (1, 2, 3, 4, 8, 16, 32):
                    view = key.page_aligned_view(page)
                    expected = key.page_aligned(page)
                    self.assertIs(view.token_ids, tokens)
                    self.assertEqual(view.raw_token_ids(), expected.raw_token_ids())
                    self.assertEqual(list(view), list(expected))
                    self.assertEqual(
                        (view.extra_key, view.cache_salt), ("adapter", "tenant")
                    )
                    self.assertEqual(len(view), len(expected))
                    for at in range(0, len(expected), page):
                        self.assertEqual(
                            view.child_key_at(at, page), expected.child_key_at(at, page)
                        )
                        self.assertEqual(
                            expected[at:].match_at(view, at, page), len(expected) - at
                        )
                    self.assertEqual(key.limit, limit)
                    self.assertEqual(key.is_bigram, bigram)

    def test_no_borrowed_tail_or_alias_on_resumed_requests(self):
        seen = []
        cache = SimpleNamespace(
            window_reprefill_tail_tokens=lambda req: 3, touch_prefix=seen.append
        )
        req = SimpleNamespace(
            origin_input_ids=array("q", range(17)),
            output_ids=array("q"),
            extra_key="adapter",
            cache_salt="tenant",
        )
        touch_waiting_prefix(req, cache)
        self.assertIs(seen[0].token_ids, req.origin_input_ids)
        self.assertEqual(list(seen[0]), list(range(14)))
        self.assertEqual((seen[0].extra_key, seen[0].cache_salt), ("adapter", "tenant"))
        req.output_ids.extend(range(17, 25))
        touch_waiting_prefix(req, cache)
        self.assertIsNot(seen[1].token_ids, req.origin_input_ids)
        self.assertEqual(list(seen[1]), list(range(22)))
        self.assertEqual(req.origin_input_ids, array("q", range(17)))

    def test_split_never_retains_a_query_buffer(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="test")
        for bigram in (False, True):
            for touch in (False, True):
                tree = RadixCache.create_simulated(page_size=4)
                tree.is_eagle = bigram
                tokens = array("q", range(17))
                key = RadixKey(tokens, "adapter", cache_salt="tenant")
                tree.insert(InsertParams(key=key, value=torch.arange(17)))
                self.assertEqual(
                    len(next(iter(tree.root_node.children.values())).key), 16
                )
                # An insert owns the aligned slice. A lookup can split this
                # stored edge, but neither piece may keep the caller's array.
                tokens[0] = -1
                query = array("q", range(17))
                ref = weakref.ref(query)
                partial = RadixKey(query, "adapter", limit=10, cache_salt="tenant")
                if touch:
                    tree.touch_prefix(partial)
                else:
                    hit = tree.match_prefix(MatchPrefixParams(key=partial))
                    self.assertEqual(hit.device_prefix_len, 8)
                query[0] = -2
                del partial, query
                self.assertIsNone(ref())
                edge = next(iter(tree.root_node.children.values()))
                self.assertEqual(len(edge.key), 8)
                for salt, wanted in (("tenant", 16), ("other", 0)):
                    full = RadixKey(array("q", range(17)), "adapter", cache_salt=salt)
                    self.assertEqual(
                        tree.match_prefix(
                            MatchPrefixParams(key=full)
                        ).device_prefix_len,
                        wanted,
                    )


if __name__ == "__main__":
    unittest.main()
