"""The per-request diagnostic lines of the KV offload to decode DRAM.

Off by default behind one switch. When on, the decode writes one line per
offer, with the reason it offered nothing, and the prefill one line per push
and per received offer; each line starts with "[dram-offload] diag" so a log
filter on "dram-offload" keeps it. The lines use what the code already
computed: no extra cache match and no extra cross-rank collective.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, create_autospec, patch

from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.disaggregation.decode_dram_offload import (
    decode_dram_prefix_offerer,
    prefill_dram_victim_pusher,
)
from sglang_tpu.disaggregation.decode_dram_offload.decode_dram_prefix_offerer import (
    DecodeDramPrefixOfferer,
)
from sglang_tpu.disaggregation.decode_dram_offload.rank_lockstep import (
    DramOffloadWorkerContext,
    RankLockstep,
)
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.testing.decode_dram_offload import (
    ROOM,
    HostRecallEdgeCasesFixture,
    PrefillPusherFixture,
    RecallLifecycleFixture,
)

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

DIAG = tpu_envs.SGLANG_DRAM_OFFLOAD_DIAG
PREFIX = "[dram-offload] diag"
_LOGGER = prefill_dram_victim_pusher.logger


def _fields(line):
    return dict(part.split("=", 1) for part in line.split() if "=" in part)


class _Node:
    """A radix node with only what the host-tier walk reads."""

    def __init__(self, nid, parent, tokens, *, device, host, pending, swa_host):
        self.id, self.parent, self.children = nid, parent, {}
        self.key = list(range(tokens))
        start = nid * 100
        self.component_data = {
            ComponentType.FULL: SimpleNamespace(
                value=list(range(tokens)) if device else None,
                host_value=list(range(start, start + tokens)) if host else None,
            ),
            ComponentType.SWA: SimpleNamespace(
                value=None,
                host_value=list(range(start, start + tokens)) if swa_host else None,
            ),
        }
        self.write_through_pending_id = 1 if pending else None


def _chain_cache(*segments):
    """A tree of one path, root first; each segment is a dict of _Node
    options with ``tokens``. ``match_prefix`` returns the path's last node
    and counts its calls."""
    root = SimpleNamespace(id=0, parent=None, children={})
    nodes, parent = {0: root}, root
    for nid, seg in enumerate(segments, start=1):
        opts = dict(device=False, host=True, pending=False, swa_host=True)
        opts.update(seg)
        node = _Node(nid, parent, opts.pop("tokens"), **opts)
        parent.children[nid] = node
        nodes[nid] = parent = node
    cache = SimpleNamespace(
        tree_core=SimpleNamespace(root_node=root, node_by_id=nodes.__getitem__),
        match_prefix=MagicMock(return_value=SimpleNamespace(best_match_node=parent.id)),
        # The offered path is host-locked.
        inc_host_lock_ref=MagicMock(),
    )
    return cache


def _host_pool():
    return SimpleNamespace(_to_page_ids=lambda indices: list(indices))


def _decode_req(num_tokens):
    return SimpleNamespace(
        req=SimpleNamespace(
            bootstrap_room=ROOM,
            rid="rid-7",
            origin_input_ids=list(range(1000, 1000 + num_tokens)),
            extra_key=None,
            cache_salt=None,
        )
    )


class TestDecodeOfferDiagnostic(CustomTestCase):
    def _offerer(self, cache, *, agree=True, first_rank=True, window_tokens=0):
        lockstep = create_autospec(RankLockstep, instance=True)
        lockstep.agree.return_value = agree
        lockstep.is_first_rank.return_value = first_rank
        channel = MagicMock()
        ctx = DramOffloadWorkerContext(
            cache=cache,
            host_pool=_host_pool(),
            page_size=1,
            channel=channel,
            lockstep=lockstep,
            swa_host_pool=_host_pool() if window_tokens else None,
            window_tokens=window_tokens,
        )
        offerer = DecodeDramPrefixOfferer(ctx, SimpleNamespace())
        lockstep.reset_mock()
        return offerer, lockstep, channel

    def _offer_line(self, cache, prompt, **kwargs):
        with DIAG.override(True):
            offerer, lockstep, channel = self._offerer(cache, **kwargs)
        with self.assertLogs(_LOGGER, "INFO") as logs:
            offerer.offer_host_prefix(_decode_req(prompt))
        lines = [r.getMessage() for r in logs.records]
        self.assertEqual(len(lines), 1)
        self.assertTrue(lines[0].startswith(PREFIX + " offer "), lines[0])
        # No extra match, and the offer's one agreement is the only collective.
        self.assertEqual(cache.match_prefix.call_count, 1)
        self.assertEqual([c[0] for c in lockstep.method_calls], ["agree"])
        return _fields(lines[0]), channel

    def test_switch_off_logs_nothing_and_walks_nothing(self):
        cache = _chain_cache(dict(tokens=8))
        with DIAG.override(False):
            offerer, _, channel = self._offerer(cache)
        with (
            patch.object(_LOGGER, "info") as info,
            patch.object(decode_dram_prefix_offerer, "first_host_gap") as walk,
        ):
            offerer.offer_host_prefix(_decode_req(12))
        info.assert_not_called()
        walk.assert_not_called()
        channel.offer_resident_prefix.assert_called_once()

    def test_only_the_first_rank_logs(self):
        cache = _chain_cache(dict(tokens=8))
        with DIAG.override(True):
            offerer, _, _ = self._offerer(cache, first_rank=False)
        with patch.object(_LOGGER, "info") as info:
            offerer.offer_host_prefix(_decode_req(12))
        info.assert_not_called()

    def test_offered_prefix_has_every_field(self):
        cache = _chain_cache(dict(tokens=4), dict(tokens=4))
        f, channel = self._offer_line(cache, 12)
        self.assertEqual(
            f,
            {
                "room": str(ROOM),
                "rid": "rid-7",
                "prompt": "12",
                "matched": "8",
                "full_host": "8",
                "offered": "8",
                "reason": "-",
                "gap_at": "-",
                "gap_on_device": "-",
                "gap_pending": "-",
            },
        )
        channel.offer_resident_prefix.assert_called_once()

    def test_no_match(self):
        cache = _chain_cache()
        f, channel = self._offer_line(cache, 12)
        self.assertEqual((f["matched"], f["offered"]), ("0", "0"))
        self.assertEqual(f["reason"], "no_match")
        channel.offer_resident_prefix.assert_not_called()

    def test_full_not_on_host_names_the_first_node_without_a_host_copy(self):
        # The first node is only on the device; the host copy below it
        # cannot be served without it.
        cache = _chain_cache(dict(tokens=4, device=True, host=False), dict(tokens=4))
        f, channel = self._offer_line(cache, 12)
        self.assertEqual(f["reason"], "full_not_on_host")
        self.assertEqual((f["matched"], f["full_host"], f["offered"]), ("8", "0", "0"))
        self.assertEqual((f["gap_at"], f["gap_on_device"]), ("0", "1"))
        self.assertEqual(f["gap_pending"], "0")
        channel.offer_resident_prefix.assert_not_called()

    def test_pending_backup_counts_as_not_on_host(self):
        cache = _chain_cache(dict(tokens=4, device=True, pending=True))
        f, _ = self._offer_line(cache, 12)
        self.assertEqual(f["reason"], "full_not_on_host")
        self.assertEqual((f["gap_at"], f["gap_pending"]), ("0", "1"))

    def test_gap_below_an_offered_prefix_is_reported(self):
        cache = _chain_cache(dict(tokens=4), dict(tokens=4, host=False))
        f, _ = self._offer_line(cache, 12)
        self.assertEqual((f["offered"], f["reason"]), ("4", "-"))
        self.assertEqual((f["gap_at"], f["gap_on_device"]), ("4", "0"))

    def test_window_missing(self):
        cache = _chain_cache(
            dict(tokens=4, swa_host=False), dict(tokens=4, swa_host=False)
        )
        f, channel = self._offer_line(cache, 12, window_tokens=4)
        self.assertEqual(f["reason"], "window_missing")
        self.assertEqual((f["full_host"], f["offered"]), ("8", "0"))
        channel.offer_resident_prefix.assert_not_called()

    def test_ranks_disagree(self):
        cache = _chain_cache(dict(tokens=8))
        f, channel = self._offer_line(cache, 12, agree=False)
        self.assertEqual(f["reason"], "ranks_disagree")
        self.assertEqual((f["full_host"], f["offered"]), ("8", "0"))
        channel.offer_resident_prefix.assert_not_called()


class TestPushDiagnostic(PrefillPusherFixture, CustomTestCase):
    def setUp(self):
        with DIAG.override(True):
            super().setUp()

    def test_settled_push_logs_its_path_decode_and_outcome(self):
        sent = self.offer_once()
        self.replies[sent["seq"]] = True
        self.host.transfer.complete("sent")
        with self.assertLogs(_LOGGER, "INFO") as logs:
            self.pusher.advance(serving=False)
        lines = [r.getMessage() for r in logs.records if PREFIX in r.getMessage()]
        self.assertEqual(len(lines), 1)
        self.assertTrue(lines[0].startswith(PREFIX + " push "))
        f = _fields(lines[0])
        self.assertEqual((f["tokens"], f["outcome"]), ("8", "stored"))
        self.assertIn(f["decode"], ("10.0.0.1:5001", "10.0.0.2:5002"))


class TestRecallDiagnostic(
    RecallLifecycleFixture, HostRecallEdgeCasesFixture, CustomTestCase
):
    def _build(self, **kwargs):
        with DIAG.override(True):
            return super()._build(**kwargs)

    def _holding(self, tokens):
        from array import array

        from sglang.srt.mem_cache.radix_cache import RadixKey
        from sglang_tpu.disaggregation.decode_dram_offload import radix_host_ops

        mgr = self._scripted()
        mgr.decode_peer.return_value = ("10.0.0.2", 5)
        cache, _, puller = self._build(host_capacity=64, mgr=mgr)
        req = self._req()
        host = cache.cache_controller.host
        radix_host_ops.insert_host_prefix(
            cache,
            RadixKey(array("q", req.origin_input_ids[:tokens])),
            host.alloc(tokens),
            1,
        )
        return puller, req

    def _recall_line(self, puller, req):
        with self.assertLogs(_LOGGER, "INFO") as logs:
            puller.advance([req], waiting_reqs=[])
        lines = [r.getMessage() for r in logs.records if PREFIX in r.getMessage()]
        self.assertEqual(len(lines), 1)
        self.assertTrue(lines[0].startswith(PREFIX + " recall "))
        return _fields(lines[0])

    def test_covered_offer_is_filtered(self):
        puller, req = self._holding(20)
        f = self._recall_line(puller, req)
        self.assertEqual(
            (f["offered"], f["covered"], f["outcome"], f["why"]),
            ("16", "20", "filtered", "covered"),
        )
        self.assertEqual(f["decode"], "10.0.0.2:5")

    def test_longer_offer_is_taken(self):
        puller, req = self._holding(8)
        f = self._recall_line(puller, req)
        self.assertEqual(
            (f["offered"], f["covered"], f["outcome"]), ("16", "8", "taken")
        )
        self.assertEqual((f["first_page"], f["pages"]), ("8", "8"))

    def test_offer_this_rank_needs_none_of(self):
        puller, req = self._holding(20)

        def another_rank_holds_four_pages(rows, op):
            if len(rows) == 2 and rows[1] == [20, 0, 0, 0]:
                return [rows[0], [4, 0, 0, 0]]
            return rows

        with patch.object(
            puller._lockstep, "reduce", side_effect=another_rank_holds_four_pages
        ):
            f = self._recall_line(puller, req)
        self.assertEqual((f["outcome"], f["why"]), ("filtered", "local_covered"))
        self.assertEqual(f["covered"], "4")


if __name__ == "__main__":
    unittest.main()
