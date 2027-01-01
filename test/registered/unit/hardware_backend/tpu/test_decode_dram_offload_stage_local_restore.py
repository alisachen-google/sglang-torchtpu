"""Real CPU collectives over synthetic stage blocks and in-memory DMA."""

import datetime
import threading
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from sglang.test.ci.ci_register import register_cpu_ci

from sglang_tpu.disaggregation.decode_dram_offload.rank_lockstep import RankLockstep
from sglang_tpu.disaggregation.decode_dram_offload.stage_local_restore import (
    HeadExchange,
    Restore,
    StageLocalRestore,
    _shared_strips,
    prefix_pages,
)
from sglang_tpu.disaggregation.decode_dram_offload.stage_pool_builder import (
    full_tags,
    stage_pool_layout,
)
from sglang_tpu.disaggregation.raiden.dram_offload_channel import StagePushPart
from sglang_tpu.disaggregation.raiden.serde import VictimPush

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

PAGE = 128
RUN = 2 * 2 * PAGE
TAGS = ("fa.l3", "fa.l7", "fa.l11", "fa.l15")
# Deliberately different layer order on each stage and at D.
STAGES = ((3, 1), (0, 2))
OFFER = (5, 9, 2, 0, 6, 4, 1, 3)
FULL = [10, 15, 6, 9, 4, 5, 7]
SIDE = [1, 2]


def buffers(tags, tp):
    tensors = [torch.empty(32, 4 // tp, 2, 1, PAGE, dtype=torch.uint8) for _ in tags]
    pipe = SimpleNamespace(
        manager=SimpleNamespace(attn_tp_size=tp, pp_size=1),
        producer=tp == 1,
        pools=[{"tag": tag, "seq_along_lane": True} for tag in tags],
        tensors=tensors,
        _total_kv_heads=lambda: 2,
        moves_state=False,
        ring=None,
        stripe=None,
        early_parts=False,
        stage_parts=False,
    )
    host = SimpleNamespace(
        transfer=SimpleNamespace(_device_tensors=[[t] for t in tensors])
    )
    return host, pipe


def layouts():
    host, pipe = buffers(TAGS, 2)
    target = stage_pool_layout(host, stage=0, stages=1, pipeline=pipe)
    src = []
    for rank, layer_ids in enumerate(STAGES):
        host, pipe = buffers([TAGS[layer] for layer in layer_ids], 1)
        src.append(stage_pool_layout(host, stage=rank, stages=2, pipeline=pipe))
    return src, target


def test_layer_identity_and_wire_compatibility():
    src, target = layouts()
    push = VictimPush(
        prefill="a",
        seq=1,
        ack_endpoint="peer",
        tokens=[],
        blocks=[],
        stage=0,
        stages=2,
        layout=list(src[0].tensors),
        page_bytes=src[0].page_bytes,
    )

    def read():
        return StagePushPart.of(VictimPush.from_frames(push.to_frames())).layout

    previous = read()
    assert not previous.full_tags
    assert HeadExchange.plan([previous, src[1]], target) is None
    push.stage_full_tags = list(src[0].full_tags)
    assert read() == src[0]
    assert previous.fingerprint() != read().fingerprint()
    assert HeadExchange.plan(src, target) == HeadExchange(STAGES, RUN)


def test_ambiguous_or_incomplete_layout_is_not_reused():
    src, target = layouts()
    for bad in (
        None,
        src[1],
        replace(src[0], stages=4),
        replace(src[0], window=True),
        replace(src[0], full_tags=src[1].full_tags),
        replace(src[0], full_tags=("fa.l0",)),
        replace(src[0], page_bytes=1),
        replace(src[0], tensors=target.tensors[:2]),
    ):
        assert HeadExchange.plan([bad, src[1]], target) is None
    host, pipeline = buffers(TAGS, 2)
    for bad in (
        {"tag": "draft.fa.l3"},
        {"seq_along_lane": False},
        {"stripes": 2},
        {"shards": 2},
    ):
        orig = pipeline.pools[0]
        pipeline.pools[0] = {**orig, **bad}
        assert not full_tags(pipeline, host.transfer)
        pipeline.pools[0] = orig
    host.transfer._device_tensors.reverse()
    assert not full_tags(pipeline, host.transfer)


def test_select_whole_pages_between_hit_and_window_only():
    for offer in ((), OFFER[:4], OFFER):
        for hit in range(10):
            for window in range(1, len(FULL) + 2):
                got = prefix_pages(
                    offer, FULL, list(range(window)), hit * PAGE, PAGE, 32
                )
                assert got == offer[hit : hit + max(0, len(FULL) - window)]
    for full, side, prefix in (
        (FULL, [], 0),
        (FULL, SIDE, PAGE + 1),
        (FULL, SIDE, -PAGE),
        ([*FULL, 10], SIDE, 0),
        ([*FULL, 0], SIDE, 0),
        ([*FULL, 32], SIDE, 0),
    ):
        assert not prefix_pages(OFFER, full, side, prefix, PAGE, 32)


def test_timeout_keeps_pages_until_late_ack():
    local = object.__new__(StageLocalRestore)
    local.host = Mock()
    job = local.slot = Restore(11, (0,), object(), future=Mock())
    job.future.done.return_value = True
    job.future.exception.return_value = None
    job.future.result.return_value = False
    event = Mock()
    event.synchronize.side_effect = TimeoutError
    event.query.side_effect = [TimeoutError, False, True]
    with pytest.raises(TimeoutError):
        local._wait(job, event)
    assert job.failed() and job.active()
    for _ in range(2):
        local.drain()
        assert job.active()
        local.host.free.assert_not_called()
    local.drain()
    local.drain()
    assert not job.active() and job.failed()
    local.host.free.assert_called_once_with(job.indices)


def body(layer, page, dst):
    return bytes((layer, page, dst, 0xAB)) * (RUN // 4)


class Memory:
    def __init__(self, rank):
        self.rank = rank
        self.host = {}
        self.device = {}
        self.paused = threading.Event()
        self.proceed = threading.Event()
        self.corrupt = False
        self.loads = 0

    def write_block_bytes(self, layer, page, data):
        assert len(data) == RUN
        self.host[layer, page] = data

    def read_block_bytes(self, layer, page):
        return self.host[layer, page]

    def load(self, host, device):
        def finish():
            self.paused.set()
            assert self.proceed.wait(10)
            for dst, src in zip(device, host):
                for layer in range(len(TAGS)):
                    self.device[layer, dst] = self.host[layer, src]
            self.loads += 1

        return SimpleNamespace(synchronize=finish)

    def backup(self, device, host):
        def finish():
            for dst, src in zip(host, device):
                for layer in range(len(TAGS)):
                    if not self.corrupt:
                        self.host[layer, dst] = self.device[layer, src]

        return SimpleNamespace(synchronize=finish)


def two_ranks(rank, path):
    dist.init_process_group(
        "gloo",
        init_method=path,
        rank=rank,
        world_size=2,
        timeout=datetime.timedelta(seconds=45),
    )
    mem = Memory(rank)

    def read(layer, page):
        return b"".join(body(STAGES[rank][layer], page, d) for d in range(2))

    source = SimpleNamespace(_mgr=SimpleNamespace(read_block_bytes=read))
    pools = SimpleNamespace(
        rank=rank,
        decode_ranks=2,
        local_full_layout=layouts()[0][rank],
        has=lambda i, draft=False: not draft,
        transfer=lambda i: source,
    )
    host, pipe = buffers(TAGS, 2)
    host.alloc = Mock(return_value=torch.arange(PAGE, 3 * PAGE))
    host.free = Mock()
    host.transfer.num_host_pages = 16
    host.transfer._mgr = mem
    host.transfer.load = mem.load
    host.transfer.backup = mem.backup
    local = StageLocalRestore(
        pools=pools,
        host=host,
        pipeline=pipe,
        lockstep=RankLockstep(dist.group.WORLD),
        page_size=PAGE,
        buffer_pages=4,
        min_pages=2,
        verify=True,
    )
    try:
        # A hit on one rank or a lack of scratch demotes the entire group.
        local.reserve(8, OFFER, len(OFFER) * PAGE if rank else 0)
        host.alloc.assert_not_called()
        indices = host.alloc.return_value
        if rank == 1:
            host.alloc.return_value = None
        local.reserve(9, OFFER)
        assert local.activate(9, FULL, SIDE, PAGE) == (0, None)
        assert host.free.call_count == int(rank == 0)
        host.free.reset_mock()
        host.alloc.return_value = indices
        local.reserve(10, OFFER)
        assert not mem.paused.is_set()
        local.close(10)
        assert local.slot.future.result(timeout=10)
        assert not mem.loads
        local.reserve(11, OFFER)
        count, job = local.activate(11, FULL, SIDE, PAGE)
        assert count == 5 and job.active()
        assert mem.paused.wait(10)
        local.close(11)
        local.reserve(12, OFFER)
        assert local.activate(12, FULL, SIDE, PAGE) == (0, None)
        assert local.active(11) and host.free.call_count == 1
        mem.proceed.set()
        assert job.future.result(timeout=10)
        assert mem.device == {
            (layer, dst): body(layer, src, rank)
            for layer in range(len(TAGS))
            for dst, src in zip(FULL[:count], OFFER[1:])
        }
        assert local.strips.shape == (2, 2, 2, 2, 2, RUN)
        host.alloc.assert_called_with(2 * PAGE)
        assert mem.loads == 3 and host.free.call_count == 2
        assert not job.active() and not job.failed()
        # Lose the verification copy on one rank only. Both must fail.
        local.reserve(13, OFFER)
        mem.corrupt = rank == 1
        _, bad = local.activate(13, FULL, SIDE, 0)
        assert not bad.future.result(timeout=10)
        assert bad.failed() and not bad.active() and host.free.call_count == 3
        local.reserve(14, OFFER)
        assert local.activate(14, FULL, SIDE, 0) == (0, None)
        # Both ranks decline the exchange if any rank cannot map it.
        with patch("os.open", side_effect=PermissionError):
            assert _shared_strips(rank, local.group, local.vote, (2, 2, 128)) is None
        with patch("os.posix_fallocate", side_effect=OSError):
            assert _shared_strips(rank, local.group, local.vote, (2, 2, 128)) is None
    finally:
        mem.proceed.set()
        local.worker.shutdown(wait=True)
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_live_collectives_and_cancellation(tmp_path, monkeypatch):
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    mp.spawn(two_ranks, args=((tmp_path / "control").as_uri(),), nprocs=2, join=True)


def single_rank_restore(budget, *, verify=True):
    mem = Memory(0)
    mem.proceed.set()
    host = SimpleNamespace(
        transfer=SimpleNamespace(_mgr=mem, load=mem.load, backup=mem.backup)
    )
    local = StageLocalRestore(
        pools=SimpleNamespace(rank=0),
        host=host,
        pipeline=None,
        lockstep=None,
        page_size=PAGE,
        buffer_pages=budget,
        min_pages=1,
        verify=verify,
    )
    local.exchange = HeadExchange((tuple(range(len(TAGS))),), RUN)
    local.vote = Mock()
    local.vote.all.side_effect = lambda ok: ok
    local.source = SimpleNamespace(
        _mgr=SimpleNamespace(read_block_bytes=lambda layer, page: body(layer, page, 0))
    )
    local.strips = np.zeros(
        (local.banks, 1, 1, len(TAGS), local.strip_pages, RUN), dtype=np.uint8
    )
    slot = Restore(1, (), torch.arange(PAGE, (local.strip_pages + 1) * PAGE))
    return local, mem, slot


@pytest.mark.parametrize("budget", [1, 2, 3, 4, 5, 8, 16, 17])
def test_strip_budget_and_one_page_tail(budget):
    local, mem, slot = single_rank_restore(budget)
    try:
        assert local.strips.nbytes <= budget * len(TAGS) * RUN
        n = 3 * local.strip_pages + 1
        pages = list(range(n, 0, -1))
        dst = list(range(1, n + 1))
        costs = local._copy(slot, pages, dst)
        assert 0 <= costs["inflight_pack_s"] <= costs["read_s"]
        if budget == 1:
            assert costs["inflight_pack_s"] == 0
        assert slot.pending is None
        assert mem.device == {
            (i, out): body(i, src, 0)
            for i in range(len(TAGS))
            for src, out in zip(pages, dst)
        }
        assert mem.loads == 4
        assert local.vote.all.call_count == (8 if budget == 1 else 5)
    finally:
        local.worker.shutdown(wait=True)


def test_failure_publishing_next_strip_votes_against_the_room():
    local, mem, slot = single_rank_restore(4)
    try:

        def read(layer, page):
            if page == 7:
                raise ValueError("could not read the next strip")
            return body(layer, page, 0)

        local.source._mgr.read_block_bytes = read
        with pytest.raises(ValueError, match="could not read"):
            local._copy(slot, [2, 3, 7], [4, 5, 6])
        assert mem.loads == 1 and slot.pending is None
        assert [c.args for c in local.vote.all.call_args_list] == [(True,), (False,)]
    finally:
        local.worker.shutdown(wait=True)


def test_reads_next_bank_after_dispatch_before_wait():
    local, mem, slot = single_rank_restore(4)
    log = []
    read = local.source._mgr.read_block_bytes
    load = mem.load

    def observe(layer, page):
        if layer == 0:
            log.append(("read", page))
        return read(layer, page)

    def issue(host, device):
        log.append(("dispatch", tuple(device)))
        event = load(host, device)

        def wait():
            log.append(("wait", tuple(device)))
            event.synchronize()

        return SimpleNamespace(synchronize=wait)

    local.source._mgr.read_block_bytes = observe
    local.host.transfer.load = issue
    try:
        costs = local._copy(slot, [2, 3, 7], [4, 5, 6])
        assert log == [
            ("read", 2),
            ("read", 3),
            ("dispatch", (4, 5)),
            ("read", 7),
            ("wait", (4, 5)),
            ("dispatch", (6,)),
            ("wait", (6,)),
        ]
        assert mem.loads == 2 and slot.pending is None
        assert costs["read_s"] >= 0 and costs["inflight_pack_s"] >= 0
        assert len(mem.device) == len(TAGS) * 3
    finally:
        local.worker.shutdown(wait=True)


@pytest.mark.parametrize("fail_read", [False, True])
def test_timed_out_upload_keeps_scratch_when_filling_the_other_bank(fail_read):
    local, mem, slot = single_rank_restore(4)
    upload = Mock()
    upload.synchronize.side_effect = TimeoutError("first upload")
    local.host.transfer.load = Mock(return_value=upload)
    read = local.source._mgr.read_block_bytes
    seen = []

    def trigger(layer, page):
        seen.append(page)
        if fail_read and page == 7:
            raise ValueError("next source unavailable")
        return read(layer, page)

    local.source._mgr.read_block_bytes = trigger
    local.host.free = Mock()
    local.slot = slot
    slot.future = Mock()
    slot.future.done.return_value = True
    try:
        with pytest.raises(TimeoutError, match="first upload"):
            local._copy(slot, [2, 3, 7], [4, 5, 6])
        assert 7 in seen and slot.pending is upload and slot.active()
        upload.synchronize.assert_called_once_with()
        assert [c.args for c in local.vote.all.call_args_list] == [(True,), (False,)]
        assert local.host.transfer.load.call_count == 1
        upload.query.side_effect = [False, True]
        local.drain()
        local.host.free.assert_not_called()
        local.drain()
        local.drain()
        local.host.free.assert_called_once_with(slot.indices)
        assert slot.pending is None and not slot.active()
    finally:
        local.worker.shutdown(wait=True)
