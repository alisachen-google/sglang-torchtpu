"""Transfer-status polling must fail, not hang, when attention ranks diverge.

The prefill scheduler MIN-reduces every queued request's KV-transfer status
across its attention TP/CP ranks on each loop iteration. A rank that never
reaches that collective (blocked in a native poll, holding a lock) or that
reaches it with a different number of requests parks every peer in the gloo
all_reduce until the CPU group's multi-hour timeout; forwards stop, nothing
is logged, and health endpoints that bypass generation keep answering.
"""

import multiprocessing
import os
import sys
import tempfile
import time
import unittest
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist

from sglang.srt.disaggregation import utils
from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.utils import poll_and_all_reduce_attn_cp_tp_group
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=150, suite="base-a-test-cpu")

WORLD_SIZE = 4
EXIT_COMPLETED = 0
EXIT_RAISED = 7
EXIT_POLL_RAISED = 8


class _Poller:
    def __init__(self, state=KVPoll.WaitingForInput, block=False, raise_=False):
        self._state = state
        self._block = block
        self._raise = raise_

    def poll(self):
        if self._block:
            time.sleep(1e9)
        if self._raise:
            raise RuntimeError("native poll failed")
        return self._state


def _check_packed_polls(rank):
    group = dist.group.WORLD
    for size in (0, 1, 2, 15, 16, 23, 24, 25, 40, 41, 64, 254, 255, 256, 511):
        expected = [i % 5 for i in range(size)]
        # Make a different rank responsible for each minimum, including
        # failures in the tail and high nibbles with bit 63 set.
        pollers = [
            _Poller(state if i % WORLD_SIZE == rank else KVPoll.Success)
            for i, state in enumerate(expected)
        ]
        with patch.object(dist, "all_reduce", wraps=dist.all_reduce) as reduce:
            assert utils.poll_and_all_reduce(pollers, group) == expected
            assert reduce.call_count == 1 + (size > 24)
            first = reduce.call_args_list[0]
            assert first.kwargs["op"] == dist.ReduceOp.BAND
            assert first.args[0].numel() == 2

    for small, large in [
        (0, 1),
        (23, 24),
        (24, 25),
        (254, 255),
        (255, 256),
        (256, 511),
    ]:
        pollers = [_Poller() for _ in range(small if rank == 0 else large)]
        try:
            utils.poll_and_all_reduce(pollers, group)
        except RuntimeError as exc:
            assert "poll count differs across ranks" in str(exc)
        else:
            raise AssertionError("a rank accepted a different queue length")

    for i, bad in [(0, -1), (17, 5), (28, 16)]:
        pollers = [_Poller() for _ in range(29)]
        if rank == 0:
            pollers[i] = _Poller(bad)
        try:
            utils.poll_and_all_reduce(pollers, group)
        except RuntimeError as exc:
            assert "invalid" in str(exc)
        else:
            raise AssertionError("a rank accepted an invalid packed status")

    # The saturated header alone must never authorize a variable-size vote.
    for size in (65534, 65535, 65536):
        local = [KVPoll.Success if rank else KVPoll.Transferring] * size
        assert utils._reduce_gloo_polls(local, group) == [KVPoll.Transferring] * size
    try:
        utils._reduce_gloo_polls([KVPoll.Success] * (65535 + rank), group)
    except RuntimeError as exc:
        assert "poll count differs across ranks" in str(exc)
    else:
        raise AssertionError("saturated lengths hid a mismatch")

    # The metadata gate must run before the minimum crosses ranks.
    buffers = SimpleNamespace(bootstrap_room=torch.tensor([[int(rank != 0)]]))
    req = SimpleNamespace(
        req=SimpleNamespace(bootstrap_host="pp"), metadata_buffer_index=0
    )
    assert utils.poll_and_all_reduce(
        [_Poller(KVPoll.Success)], group, decode_reqs=[req], metadata_buffers=buffers
    ) == [KVPoll.Transferring]

    # A failure on one rank must still wait for every other rank to drain.
    failed = _Poller(KVPoll.Failed if rank == 0 else KVPoll.Success)
    failed.group_failure_requires_drain = True
    quiesced = []
    failed.quiesce_group_failure = lambda: quiesced.append(True)
    failed.drained = lambda: rank != WORLD_SIZE - 1
    assert utils.poll_and_all_reduce([failed], group) == [KVPoll.Transferring]
    assert quiesced == [True]
    failed.drained = lambda: True
    assert utils.poll_and_all_reduce([failed], group) == [KVPoll.Failed]
    assert quiesced == [True, True]

    # With two nontrivial groups, preserve separate TP and CP minima.
    tp = [dist.new_group(ranks) for ranks in ([0, 1], [2, 3])]
    cp = [dist.new_group(ranks) for ranks in ([0, 2], [1, 3])]
    both = [_Poller(KVPoll.Success if rank else KVPoll.Bootstrapping)]
    with patch.object(dist, "all_reduce", wraps=dist.all_reduce) as reduce:
        assert poll_and_all_reduce_attn_cp_tp_group(
            both, cp[rank % 2], tp[rank // 2]
        ) == [KVPoll.Bootstrapping]
        assert reduce.call_count == 4
        assert all(c.kwargs["op"] == dist.ReduceOp.MIN for c in reduce.call_args_list)


def _rank_main(
    rank, rendezvous, ready, done, scenario, reduce_timeout_s, check_count, linger
):
    os.environ["SGLANG_DISAGGREGATION_POLL_ALLREDUCE_TIMEOUT"] = str(reduce_timeout_s)
    os.environ["SGLANG_DISAGGREGATION_POLL_CHECK_COUNT"] = "1" if check_count else "0"
    # Mirrors production, where the CPU group's own timeout is hours.
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=WORLD_SIZE,
        timeout=timedelta(seconds=600),
    )
    pollers = [_Poller() for _ in range(3)]
    odd_rank = WORLD_SIZE - 1
    if scenario == "blocked" and rank == odd_rank:
        pollers[1] = _Poller(block=True)
    elif scenario == "raise" and rank == odd_rank:
        pollers[1] = _Poller(raise_=True)
    elif scenario == "mismatch" and rank == 0:
        pollers.pop()
    # One CP rank per TP rank, as in the incident topology; new_group is itself
    # a collective, so every rank creates every singleton.
    singletons = [dist.new_group([r]) for r in range(WORLD_SIZE)]
    dist.barrier()
    ready.set()
    if scenario == "packed":
        _check_packed_polls(rank)
        done.set()
        return
    try:
        poll_and_all_reduce_attn_cp_tp_group(
            pollers, singletons[rank], dist.group.WORLD
        )
    except RuntimeError as e:
        code = EXIT_POLL_RAISED if "native poll failed" in str(e) else EXIT_RAISED
        print(f"rank {rank}: {e}", file=sys.stderr, flush=True)
        sys.exit(code)
    done.set()
    if linger:
        # A production rank that completes keeps running its loop, so its gloo
        # connections stay open; exiting here would instead make the peers'
        # collective fail with "connection closed by peer".
        time.sleep(1e9)
    sys.exit(EXIT_COMPLETED)


@unittest.skipUnless(dist.is_gloo_available(), "requires Gloo")
class TestTransferPollRankDesync(CustomTestCase):
    def _run(self, scenario, *, reduce_timeout_s, check_count, wait_s, linger=False):
        """Per rank (exit code, completed): exit code is None for a rank still
        running wait_s after every rank has initialized and is about to poll."""
        context = multiprocessing.get_context("spawn")
        with tempfile.TemporaryDirectory() as directory:
            rendezvous = str(Path(directory) / "rendezvous")
            ready = [context.Event() for _ in range(WORLD_SIZE)]
            done = [context.Event() for _ in range(WORLD_SIZE)]
            processes = [
                context.Process(
                    target=_rank_main,
                    args=(
                        rank,
                        rendezvous,
                        ready[rank],
                        done[rank],
                        scenario,
                        reduce_timeout_s,
                        check_count,
                        linger,
                    ),
                )
                for rank in range(WORLD_SIZE)
            ]
            try:
                for process in processes:
                    process.start()
                for event in ready:
                    self.assertTrue(event.wait(timeout=120), "rank did not start")
                deadline = time.monotonic() + wait_s
                while time.monotonic() < deadline and any(
                    p.is_alive() for p in processes
                ):
                    time.sleep(0.1)
                return [p.exitcode for p in processes], [e.is_set() for e in done]
            finally:
                for process in processes:
                    if process.is_alive():
                        process.terminate()
                        process.join(timeout=5)

    def test_gloo_packed_status_counts_and_failure_drain(self):
        codes, done = self._run(
            "packed", reduce_timeout_s=5, check_count=True, wait_s=45
        )
        self.assertEqual(codes, [EXIT_COMPLETED] * WORLD_SIZE)
        self.assertEqual(done, [True] * WORLD_SIZE)

    def test_agreeing_ranks_complete(self):
        codes, _ = self._run("none", reduce_timeout_s=5, check_count=True, wait_s=30)
        self.assertEqual(codes, [EXIT_COMPLETED] * WORLD_SIZE)

    def test_blocked_rank_hangs_every_peer_without_bound(self):
        """The failure mode: no rank returns, raises or logs."""
        codes, _ = self._run("blocked", reduce_timeout_s=0, check_count=False, wait_s=6)
        self.assertEqual(codes, [None] * WORLD_SIZE)

    def test_blocked_rank_makes_peers_raise_within_bound(self):
        codes, _ = self._run(
            "blocked", reduce_timeout_s=2, check_count=False, wait_s=30
        )
        self.assertEqual(codes[:-1], [EXIT_RAISED] * (WORLD_SIZE - 1))
        self.assertIsNone(codes[-1])

    def test_poll_count_mismatch_hangs_longer_ranks_without_check(self):
        """Gloo completes the shortest rank with a bogus result; peers wait."""
        codes, done = self._run(
            "mismatch", reduce_timeout_s=0, check_count=False, wait_s=6, linger=True
        )
        self.assertEqual(codes, [None] * WORLD_SIZE)
        self.assertEqual(done, [True] + [False] * (WORLD_SIZE - 1))

    def test_poll_count_mismatch_raises_on_every_rank_with_check(self):
        codes, _ = self._run(
            "mismatch", reduce_timeout_s=5, check_count=True, wait_s=30
        )
        self.assertEqual(codes, [EXIT_RAISED] * WORLD_SIZE)

    def test_raising_poll_makes_peers_raise_within_bound(self):
        codes, _ = self._run("raise", reduce_timeout_s=2, check_count=True, wait_s=30)
        self.assertEqual(codes[:-1], [EXIT_RAISED] * (WORLD_SIZE - 1))
        self.assertEqual(codes[-1], EXIT_POLL_RAISED)


if __name__ == "__main__":
    unittest.main()
