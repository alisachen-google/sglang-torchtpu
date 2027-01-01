"""Hooks of the offload to decode DRAM into the scheduler, the P/D queues and
the radix cache: the lifecycle wrappers listed in ``_patch_targets``; core
itself is unchanged (why, and when to remove them: patches.py).

The L2 controller (``TpuDMAHybridCacheController``) offloads KV from device
memory to this engine's host pool. With the switch on it also holds this
engine's end of the extension to decode DRAM (``decode_dram_extension``, set
by ``attach_dram_offload_extension``): the prefill pushes cold branches to the
decode that served them (prefill_dram_victim_pusher.py) and recalls them when
they return (prefill_dram_prefix_puller.py); the decode lands pushed branches
(decode_dram_victim_receiver.py) and offers them back
(decode_dram_prefix_offerer.py). L2 knows neither requests nor peers, so the
P/D backend supplies a channel to the peer rank and a bootstrap step in which
recall must finish. The channel transfers pages between the peers' host pools.

Installed only with SGLANG_ENABLE_PREFILL_KV_OFFLOAD_TO_DECODE_DRAM=1;
startup_validation.py refuses the settings the offload does not support.
"""

from __future__ import annotations

import functools
import logging
import time
import weakref
from typing import Any, Callable, Optional, Union

import msgspec

from sglang.srt.disaggregation.decode import DecodePreallocQueue, DecodeTransferQueue
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.environ import envs as srt_envs
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang_tpu.disaggregation.decode_dram_offload import offload_trace, stage_service
from sglang_tpu.disaggregation.decode_dram_offload.decode_dram_prefix_offerer import (
    DecodeDramPrefixOfferer,
)
from sglang_tpu.disaggregation.decode_dram_offload.decode_dram_victim_receiver import (
    DecodeDramVictimReceiver,
)
from sglang_tpu.disaggregation.decode_dram_offload.decode_stage_branches import (
    DecodeStageBranchOfferer,
    DecodeStageBranchReceiver,
    StagePoolSet,
)
from sglang_tpu.disaggregation.decode_dram_offload.prefill_dram_prefix_puller import (
    PrefillDramPrefixPuller,
)
from sglang_tpu.disaggregation.decode_dram_offload.prefill_dram_victim_pusher import (
    PrefillDramVictimPusher,
    log_offload_stats,
)
from sglang_tpu.disaggregation.decode_dram_offload.radix_host_ops import (
    anchor_host_pool,
    deletion_orphans_host_only_child,
    draft_swa_host_pool,
    draft_sidecar_host_pools,
    drop_device_leaf,
    offer_limit,
    swa_host_pool,
    traced_path,
    window_tokens,
)
from sglang_tpu.disaggregation.decode_dram_offload.rank_lockstep import (
    DramOffloadWorkerContext,
    RankLockstep,
)
from sglang_tpu.disaggregation.decode_dram_offload.stage_agreement import (
    StageBallot,
    Verdict,
)
from sglang_tpu.disaggregation.decode_dram_offload.stage_layout_store import (
    DEFAULT_PAGES_PER_WINDOW_PAGE,
)
from sglang_tpu.disaggregation.decode_dram_offload.stage_prefill_workers import (
    StagePrefillWorkers,
    StagePushCore,
    StageRecallCore,
)
from sglang_tpu.disaggregation.decode_dram_offload.startup_validation import (
    validate_engine_args,
)
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.tpu_dma_hybrid_cache_controller import TpuDMAHybridCacheController

logger = logging.getLogger(__name__)

_is_installed = False

# With SGLANG_PD_OFFLOAD_TRACE, on the one rank of a prefill that traces:
# (cache, its pusher, its tracer), for the wrappers of core's evictions.
_traced_prefills: list = []

# Tree core -> the push side of the pipeline stage it belongs to, for the count
# of what host eviction takes.
_stage_pushes = weakref.WeakKeyDictionary()


def _tracer_for(manager: Any) -> Optional[offload_trace.Tracer]:
    """A tracer on stage zero of a pipeline prefill and on rank zero of any
    other engine, with the trace switched on; else None."""
    if not tpu_envs.SGLANG_PD_OFFLOAD_TRACE.get():
        return None
    for name in ("pp_rank", "attn_tp_rank"):
        rank = getattr(manager, name, 0)
        if isinstance(rank, int) and rank:
            return None
    return offload_trace.Tracer()


def _trace_prefill_evictions(cache: Any, push: Any, tracer: Any) -> None:
    if tracer is not None:
        _traced_prefills[:] = [t for t in _traced_prefills if t[0] is not cache]
        _traced_prefills.append((cache, push, tracer))


class PrefillDramOffloadExtension(msgspec.Struct, frozen=True):
    """The prefill's end: recall and push, driven around each step of the
    bootstrap queue."""

    recall: PrefillDramPrefixPuller
    push: PrefillDramVictimPusher


class DecodeDramOffloadExtension(msgspec.Struct, frozen=True):
    """The decode's end: land pushed branches and offer them back, driven by
    the decode queues."""

    landing: DecodeDramVictimReceiver
    source: DecodeDramPrefixOfferer
    # Whether the decode keeps the prompts it served in its radix cache, on its
    # chips only (``_stage_decode_extension``). Only where no pushed page is in
    # that cache: there what the decode keeps and what the prefill stored in
    # its DRAM share no node, no page and no pool.
    serves_from_chips: bool = False


class PipelinePrefillOffloadExtension(msgspec.Struct, frozen=True):
    """One stage of a pipeline-parallel prefill: the decisions the stages
    vote on (stage_prefill_workers.py) and what they do (stage_prefill_ops.py).
    Its decode is tensor-parallel and uses DecodeDramOffloadExtension over the
    stage-layout workers (decode_stage_branches.py)."""

    workers: StagePrefillWorkers
    push: Any
    recall: Any
    ballot: StageBallot
    service: Optional[stage_service.DecodeService] = None


DramOffloadExtension = Union[
    PrefillDramOffloadExtension,
    DecodeDramOffloadExtension,
    PipelinePrefillOffloadExtension,
]


def attach_dram_offload_extension(
    *, cache: Any, channel: Any, scheduler: Any, decode_queue: Any = None
) -> DramOffloadExtension:
    """Extend the L2 controller to peer DRAM over the P/D backend's channel.
    A decode passes its transfer queue."""
    host_pool = anchor_host_pool(cache)
    page_size = int(scheduler.token_to_kv_pool_allocator.page_size)
    if decode_queue is not None and tpu_envs.SGLANG_RAIDEN_PIPELINE_TRANSFER.get():
        # This decode's own host cache has no windows and takes no pushed page.
        channel.bind_host_pools(host_pool)
        extension = _stage_decode_extension(
            cache, channel, scheduler, host_pool, page_size, decode_queue
        )
        cache.cache_controller.decode_dram_extension = extension
        return extension
    swa_pool = swa_host_pool(cache)
    # A windowed draft's sidecar, which startup validation accepted; None
    # (and the two-pool binding as before) without one.
    draft_pool = draft_swa_host_pool(cache)
    if draft_pool is None:
        channel.bind_host_pools(
            host_pool, swa_pool, retain_metadata=decode_queue is not None
        )
    else:
        channel.bind_host_pools(
            host_pool, swa_pool, draft_pool, retain_metadata=decode_queue is not None
        )
    manager = getattr(channel, "_mgr", None)
    pp_size = getattr(manager, "pp_size", 1)
    if decode_queue is None and isinstance(pp_size, int) and pp_size > 1:
        extension = _pipeline_prefill_extension(
            cache, channel, scheduler, host_pool, swa_pool, page_size
        )
        cache.cache_controller.decode_dram_extension = extension
        _trace_prefill_evictions(cache, extension.push, extension.push._tracer)
        return extension
    tracer = _tracer_for(manager)
    ctx = DramOffloadWorkerContext(
        cache=cache,
        host_pool=host_pool,
        page_size=page_size,
        channel=channel,
        lockstep=RankLockstep.of(scheduler),
        swa_host_pool=swa_pool,
        window_tokens=window_tokens(cache, page_size),
        draft_swa_host_pool=draft_pool,
        tracer=tracer,
    )
    extension = (
        PrefillDramOffloadExtension(
            recall=PrefillDramPrefixPuller(ctx), push=PrefillDramVictimPusher(ctx)
        )
        if decode_queue is None
        else DecodeDramOffloadExtension(
            landing=DecodeDramVictimReceiver(ctx),
            source=DecodeDramPrefixOfferer(ctx, decode_queue),
        )
    )
    cache.cache_controller.decode_dram_extension = extension
    if decode_queue is None:
        _trace_prefill_evictions(cache, extension.push, tracer)
    return extension


def _pipeline_prefill_extension(
    cache: Any,
    channel: Any,
    scheduler: Any,
    host_pool: Any,
    swa_pool: Any,
    page_size: int,
) -> PipelinePrefillOffloadExtension:
    # Imported here: torch-bound glue only a pipeline prefill needs.
    from sglang_tpu.disaggregation.decode_dram_offload.stage_prefill_ops import (
        PageByteCheck,
        StagePushOps,
        StageRecallOps,
    )

    manager = channel._mgr
    tracer = _tracer_for(manager)
    ctx = DramOffloadWorkerContext(
        cache=cache,
        host_pool=host_pool,
        page_size=page_size,
        channel=channel,
        # Each stage is one attention-TP rank (startup_validation.py).
        lockstep=RankLockstep(None),
        swa_host_pool=swa_pool,
        window_tokens=window_tokens(cache, page_size),
        tracer=tracer,
    )

    # The extension is attached while the bootstrap queue is being built, so
    # the scheduler does not hold it yet: read it when asked.
    def queued() -> list:
        return scheduler.disagg_prefill_bootstrap_queue.queue

    def serving() -> bool:
        return (
            bool(queued() or scheduler.waiting_queue)
            or not scheduler.running_batch.is_empty()
        )

    def recompute_s(prefix: int, tokens: int) -> Optional[float]:
        # Fitted at startup, the same on every stage; read when asked, the
        # scheduler extension is attached after this.
        cost = getattr(
            getattr(scheduler, "scheduler_extension", None), "chunk_cost", None
        )
        if cost is None:
            return None
        return cost.prefill_ms(prefix, tokens, manager.pp_size) / 1e3

    # The draft's KV lives in the sidecar pools of the stage that runs it, and
    # moves with the pages of that stage; the other stages have none.
    draft_pools = draft_sidecar_host_pools(cache)
    channel.bind_host_pools(
        host_pool,
        swa_pool,
        draft_pools[1],
        draft_full=draft_pools[0],
        retain_metadata=False,
    )
    byte_check = (
        PageByteCheck(page_size)
        if tpu_envs.SGLANG_PD_OFFLOAD_VERIFY_PAGES.get()
        else None
    )
    push = StagePushOps(
        ctx,
        stage=manager.pp_rank,
        stages=manager.pp_size,
        serving=serving,
        byte_check=byte_check,
        draft_pools=draft_pools,
    )
    recall = StageRecallOps(
        ctx,
        stage=manager.pp_rank,
        queued=queued,
        byte_check=byte_check,
        draft_pools=draft_pools,
        recompute_s=recompute_s,
    )
    _stage_pushes[cache.tree_core] = push
    return PipelinePrefillOffloadExtension(
        workers=StagePrefillWorkers(
            StagePushCore(push, tracer=tracer),
            StageRecallCore(
                recall, max_inflight_pages=recall.max_inflight_pages(), tracer=tracer
            ),
        ),
        push=push,
        recall=recall,
        service=stage_service.DecodeService(manager.pp_size)
        if manager.pp_rank == 0
        else None,
        ballot=StageBallot(
            _stage_votes(manager), stage=manager.pp_rank, stages=manager.pp_size
        ),
    )


def _stage_votes(manager: Any) -> Any:
    """The stages' vote store. Building it is a collective of the pipeline
    group, as the manager's own status store is; every stage builds its
    bootstrap queue, and so this, at the same point of its start."""
    from sglang.srt.disaggregation.pp_consensus_store import PPConsensusStore

    return PPConsensusStore(manager.pp_size, manager.pp_rank, manager.pp_group)


def _stage_pages_per_window_page(cache: Any, page_size: int) -> int:
    """Full pages the stage store holds per page of sliding window. The
    prefill keeps, and pushes, one window every resume stride of a branch."""
    configured = tpu_envs.SGLANG_PD_OFFLOAD_STAGE_PAGES_PER_WINDOW_PAGE.get()
    if configured:
        return configured
    window = window_tokens(cache, page_size)
    stride = srt_envs.SGLANG_HICACHE_SWA_RESUME_STRIDE.get()
    return max(DEFAULT_PAGES_PER_WINDOW_PAGE, stride // window if window else 0)


def _owned_rooms(decode_queue: Any) -> set:
    """Rooms of the requests a decode's transfer queue still holds or is
    releasing. Both are request lists: iterating one yields its requests, not
    the queue's own entries."""
    rooms = {req.bootstrap_room for req in decode_queue.queue}
    rooms.update(req.bootstrap_room for req in decode_queue._deferred_releases)
    return rooms


def _stage_decode_extension(
    cache: Any,
    channel: Any,
    scheduler: Any,
    host_pool: Any,
    page_size: int,
    decode_queue: Any,
) -> DecodeDramOffloadExtension:
    """The decode of a pipeline-parallel prefill: pushed branches go to pools
    in the prefill stages' layouts, outside this decode's radix cache.

    That cache is then the decode's alone, and keeps the prompts it served on
    its chips (``serves_from_chips``): a request of the same conversation finds
    its prefix there and the prefill sends the pages after it. The decode's
    host RAM stays the prefill's extension: a kept prefix is never copied to
    it, neither when the chips need the room (``_evict_device_leaf`` frees it)
    nor ahead of that (no copy-ahead window, which this cache would otherwise
    get as a write-back cache)."""
    from sglang_tpu.disaggregation.decode_dram_offload.stage_pool_builder import (
        build_stage_pool,
        stage_pool_layout,
    )

    manager = channel._mgr
    own = stage_pool_layout(host_pool, stage=0, stages=1)
    budget = int(tpu_envs.SGLANG_PD_OFFLOAD_STAGE_STORE_GB.get() * 2**30) or (
        own.page_bytes * int(host_pool.transfer.num_host_pages)
    )
    device = host_pool.transfer._device_tensors[0][0].device
    pools = StagePoolSet(
        rank=manager.attn_tp_rank,
        decode_ranks=manager.attn_tp_size,
        budget_bytes=budget,
        build_pool=functools.partial(build_stage_pool, device=device),
        pages_per_window_page=_stage_pages_per_window_page(cache, page_size),
    )
    channel.bind_stage_pools(pools)
    last_log = [0.0]
    landing = DecodeStageBranchReceiver(
        channel=channel,
        lockstep=RankLockstep.of(scheduler),
        pools=pools,
        page_size=page_size,
        log_stats=lambda stats: _log_nonzero(stats, "stage landing", last_log),
        tracer=_tracer_for(manager),
        resume_stride_tokens=srt_envs.SGLANG_HICACHE_SWA_RESUME_STRIDE.get(),
    )

    cache._write_back_copy_ahead = None
    if manager.attn_tp_rank == 0:
        logger.info(
            "[dram-offload] the decode keeps the prompts it served on its chips: "
            "an eviction frees them, none is copied to host RAM (no copy-ahead)"
        )
    return DecodeDramOffloadExtension(
        landing=landing,
        source=DecodeStageBranchOfferer(
            channel=channel,
            lockstep=RankLockstep.of(scheduler),
            receiver=landing,
            owned_rooms=functools.partial(_owned_rooms, decode_queue),
        ),
        serves_from_chips=True,
    )


def _extension(cache: Any) -> Optional[DramOffloadExtension]:
    controller = cache.cache_controller
    if isinstance(controller, TpuDMAHybridCacheController):
        return controller.decode_dram_extension
    return None


def _serves_from_chips(cache: Any) -> bool:
    extension = _extension(cache)
    return (
        isinstance(extension, DecodeDramOffloadExtension)
        and extension.serves_from_chips
    )


def _settle_host_transfers(extension: DramOffloadExtension) -> None:
    """A tick that does not step the P/D queues (a paused engine, a memory
    release) must still retire the transfers in flight, or the engine never
    goes idle."""
    if isinstance(extension, PipelinePrefillOffloadExtension):
        # Its transfers settle on a verdict of the ring, which a tick that
        # does not step the pipeline cannot give; keep the native reports read.
        extension.push._ctx.channel.drain_host_reads()
    elif isinstance(extension, PrefillDramOffloadExtension):
        extension.recall.free_settled_host_landings()
        extension.push.retire_settled_pushes()
    else:
        extension.source.settle_offers()
        extension.landing.finish_agreed_landings()


def _holds_host_pages_outside_tree(extension: DramOffloadExtension) -> bool:
    if isinstance(extension, PipelinePrefillOffloadExtension):
        return extension.workers.busy() or extension.recall.holds_host_landing_pages()
    if isinstance(extension, PrefillDramOffloadExtension):
        return (
            extension.recall.holds_host_landing_pages()
            or extension.push.has_pushes_in_flight()
        )
    return bool(extension.source.offers) or extension.landing.has_host_landings()


def _release_all(extension: DramOffloadExtension) -> None:
    if isinstance(
        extension, (PrefillDramOffloadExtension, PipelinePrefillOffloadExtension)
    ):
        extension.push.release_all()
        extension.recall.release_all()
        if isinstance(extension, PipelinePrefillOffloadExtension):
            extension.workers.push.reset()
            if extension.service is not None:
                extension.service.reset()
    else:
        extension.landing.release_all()
        extension.source.release_all()


def _decode_add(
    upstream: Callable, queue: DecodePreallocQueue, req: Any, *args, **kwargs
):
    """Wraps ``DecodePreallocQueue.add``: whether the decode's radix cache
    keeps the request when it finishes.

    Behind a pipeline prefill it does, on the chips only (``serves_from_chips``).
    Behind a tensor-parallel prefill the pushed sessions are in that cache, in
    the decode's host pool: a request kept beside them would share their nodes
    and be written back among their pages, so its KV is freed at its finish
    and the next turn's KV comes whole from the prefill, which holds or
    recalls it."""
    if not _serves_from_chips(queue.tree_cache):
        req.skip_radix_cache_insert = True
    return upstream(queue, req, *args, **kwargs)


def _prefill_init_kv_manager(upstream: Callable, queue: Any) -> Any:
    """Wraps ``PrefillBootstrapQueue._init_kv_manager``: refuse unsupported
    settings before the manager exists, then extend L2 over its channel."""
    scheduler = queue.scheduler
    validate_engine_args(role="prefill", scheduler=scheduler)
    manager = upstream(queue)
    attach_dram_offload_extension(
        cache=scheduler.tree_cache,
        channel=manager.dram_offload_channel,
        scheduler=scheduler,
    )
    return manager


def _decode_init_kv_manager(upstream: Callable, queue: DecodePreallocQueue) -> Any:
    """Wraps ``DecodePreallocQueue._init_kv_manager``: as on the prefill."""
    validate_engine_args(role="decode", scheduler=queue.scheduler)
    manager = upstream(queue)
    attach_dram_offload_extension(
        cache=queue.tree_cache,
        channel=manager.dram_offload_channel,
        scheduler=queue.scheduler,
        decode_queue=queue.transfer_queue,
    )
    return manager


def _move_bootstrapped(upstream: Callable, queue: Any, *args, **kwargs) -> Any:
    """Wraps ``PrefillBootstrapQueue.move_bootstrapped``: drive the prefill's
    end before the step, settle the requests that left bootstrap after it."""
    scheduler = queue.scheduler
    extension = _extension(scheduler.tree_cache)
    if isinstance(extension, PipelinePrefillOffloadExtension):
        return _move_bootstrapped_on_a_stage(
            upstream, queue, extension, *args, **kwargs
        )
    serving = (
        bool(queue.queue or scheduler.waiting_queue)
        or not scheduler.running_batch.is_empty()
    )
    # Intake and queue moves are synchronized across attention-TP ranks. Only
    # their shared idle state can skip selection without a pressure vote.
    # With bootstrap requests, piggyback the vote on recall-status agreement.
    selection_agreed = extension.recall.advance(
        queue.queue,
        waiting_reqs=scheduler.waiting_queue,
        push_under_pressure=extension.push._under_host_pressure()
        if queue.queue
        else None,
    )
    extension.push.advance(
        serving=serving, selection_agreed=selection_agreed if queue.queue else True
    )
    bootstrapped = upstream(queue, *args, **kwargs)
    # Core all-reduces the polls, so every rank bootstraps and drops the same
    # requests in a step and the tree inserts below are in step.
    for req in bootstrapped:
        extension.push.note_decode_of(
            req, recalled=extension.recall.insert_recalled_host_prefix(req)
        )
    extension.recall.drop_departed(queue.queue)
    return bootstrapped


def _move_bootstrapped_on_a_stage(
    upstream: Callable,
    queue: Any,
    extension: PipelinePrefillOffloadExtension,
    *args,
    **kwargs,
) -> Any:
    """A pipeline stage's bootstrap step. Stage zero decides which requests
    leave bootstrap and every stage moves the same ones in the same iteration.
    The offload's verdict of the iteration comes after this step
    (``_get_prefill_transferred_ids``)."""
    scheduler = queue.scheduler
    if extension.push._tracer is not None:
        extension.push._tracer.flush()
    extension.recall.unpin_departed([*queue.queue, *scheduler.waiting_queue])
    bootstrapped = upstream(queue, *args, **kwargs)
    for req in bootstrapped:
        extension.push.note_decode_of(
            req, recalled=req.bootstrap_room in extension.recall.recalled
        )
        if extension.service is not None:
            margin = extension.push._ctx.channel.decode_queue_margin(req.bootstrap_room)
            extension.service.bootstrap(req, margin)
            if margin is not None and extension.push._tracer is not None:
                extension.push._tracer.emit(
                    "decode_queue_report", room=req.bootstrap_room, margin=margin
                )
    extension.recall.drop_departed(queue.queue)
    return bootstrapped


def _choose_prefill_head(scheduler, extension, consensus):
    from sglang.srt.managers.schedule_policy import (
        CacheAgnosticPolicy,
        longest_prompt_key,
    )
    from sglang.srt.runtime_context import get_schedule

    policy = getattr(scheduler, "policy", None)
    if policy is None or policy.policy != CacheAgnosticPolicy.LPF:
        return
    if extension.service is not None:
        key = extension.service.propose(
            scheduler.waiting_queue,
            longest_prompt_key,
            get_schedule().lpf_yield_tokens_per_arrival,
        )
        policy._pd_lpf_prefix_pair = extension.service.prefix_pair
        if key is not None:
            consensus[key] = False
    # A missed admission (e.g. no free row) expires on the next iteration.
    policy._pd_lpf_order = stage_service.receive(consensus)


def _calc_priority(upstream, policy, *args, **kwargs):
    order = upstream(policy, *args, **kwargs)
    pair = getattr(policy, "_pd_lpf_order", None)
    if pair is not None:
        policy._pd_lpf_order = None
        if stage_service.apply(order, pair):
            if pair == getattr(policy, "_pd_lpf_prefix_pair", None):
                shorter = getattr(policy, "_pd_lpf_shorter", 0) + 1
                policy._pd_lpf_shorter = shorter
                if shorter == 1 or shorter % 64 == 0:
                    logger.info("PP prefill shorter transfers selected: %d", shorter)
            count = getattr(policy, "_pd_lpf_served", 0) + 1
            policy._pd_lpf_served = count
            if count == 1 or count % 64 == 0:
                logger.info("PP prefill LPF queue adjustments: %d", count)
    return order


def _get_prefill_transferred_ids(upstream: Callable, scheduler: Any) -> Any:
    """Wraps ``Scheduler._pp_pd_get_prefill_transferred_ids``, where a stage
    learns the iteration's release consensus: decided by stage zero, passed
    down the pipeline, and applied by every stage in this same iteration. The
    offload's verdict rides in it under marked keys (stage_agreement.py)."""
    extension = _extension(scheduler.tree_cache)
    if not isinstance(extension, PipelinePrefillOffloadExtension):
        return upstream(scheduler)
    rooms = [
        req.bootstrap_room for req in scheduler.disagg_prefill_bootstrap_queue.queue
    ]
    # Before the release consensus is taken or received: stage zero decides
    # from what the stages have published by then.
    extension.recall.publish_settled_rooms(rooms)
    extension.ballot.cast(extension.workers.cast(rooms))
    # An empty consensus reaches the later stages as [], the empty message of
    # point_to_point_pyobj.
    consensus = upstream(scheduler) or {}
    if extension.ballot.decides:
        consensus = {**consensus, **extension.ballot.decide()}
    extension.workers.apply(Verdict.of(consensus))
    _choose_prefill_head(scheduler, extension, consensus)
    _log_stage_counters(extension)
    return consensus


def _log_stage_counters(extension: PipelinePrefillOffloadExtension) -> None:
    byte_check = extension.recall._byte_check
    _log_nonzero(
        {
            **extension.workers.counters(),
            **{f"push_{k}": v for k, v in extension.push.stats.items()},
            # Why a recall was given up before any read: no host room.
            **{f"recall_{k}": v for k, v in extension.recall.stats.items()},
            **(byte_check.stats if byte_check is not None else {}),
        },
        "stage",
        _STAGE_LOG,
    )


_STAGE_LOG = [0.0]


def _log_nonzero(stats: dict, what: str, last: list) -> None:
    """The periodic counters line, once there is something to count."""
    if any(stats.values()):
        log_offload_stats(stats, what, last)


def _release_memory_occupation(upstream: Callable, queue: Any) -> Any:
    """Wraps ``PrefillBootstrapQueue.release_memory_occupation``: let go of
    the pages the prefill's end holds first."""
    _release_all(_extension(queue.scheduler.tree_cache))
    return upstream(queue)


def _record_scheduler_state_for_paused_engine(upstream: Callable, scheduler: Any):
    """Wraps ``Scheduler._record_scheduler_state_for_paused_engine``, a tick
    of a paused engine, which does not step the P/D queues."""
    extension = _extension(scheduler.tree_cache)
    if extension is not None:
        _settle_host_transfers(extension)
    return upstream(scheduler)


def _report_decode_queue(queue: DecodePreallocQueue, room: int) -> None:
    from sglang.srt.runtime_context import get_disagg

    manager = getattr(queue, "kv_manager", None)
    if manager is None or manager.attn_tp_rank != 0:
        return
    scheduler = queue.scheduler
    # With a staged receive a waiting user can still need a host copy.
    if (
        scheduler.enable_priority_scheduling
        or get_disagg().disaggregation_decode_host_receive_threshold < 1
    ):
        return
    capacity = min(scheduler.req_to_token_pool.size, scheduler.max_running_requests)
    if capacity <= 0:
        return
    available = scheduler.running_batch.batch_size() + len(scheduler.waiting_queue)
    manager.dram_offload_channel.set_decode_queue_margin(room, available - capacity)


def _send_kv_metadata(
    upstream: Callable,
    queue: DecodePreallocQueue,
    decode_req: Any,
    kv_indices: Any,
    page_size: int,
    *args,
    **kwargs,
) -> Any:
    """Behind a pipeline prefill the stored prefix is matched in the
    stage-layout index, whatever this decode holds in its own radix cache.

    Wraps ``DecodePreallocQueue._send_kv_metadata``: pin and offer the
    pushed prefix this decode holds for the request first, so that its
    PULL_REQ names the pages. Every rank pre-allocates the same requests in the
    same order in a step, so the host pins agree; a request the decode holds no
    page of (a host receive included) offers nothing."""
    if tpu_envs.SGLANG_RAIDEN_PIPELINE_TRANSFER.get():
        source = _extension(queue.tree_cache).source
        req = decode_req.req
        _report_decode_queue(queue, req.bootstrap_room)
        limit = offer_limit(req=req, page_size=page_size)
        source.offer_stage_prefix(
            room=req.bootstrap_room,
            # The packed array the request holds, not a list of it: the decode
            # loop waits here at every arrival, and a list of 114K tokens takes
            # three times as long to make and pack as the tokens take to hash.
            tokens=req.origin_input_ids[:limit],
            scope=(req.extra_key, req.cache_salt),
        )
    elif kwargs["decode_prefix_len"] >= page_size:
        _extension(queue.tree_cache).source.offer_host_prefix(decode_req)
    elif tpu_envs.SGLANG_PD_OFFLOAD_TRACE.get():
        tracer = _extension(queue.tree_cache).source._ctx.tracer
        if tracer is not None:
            req = decode_req.req
            tracer.emit(
                "store_offer",
                room=req.bootstrap_room,
                sid=offload_trace.sid(req.origin_input_ids),
                prompt=len(req.origin_input_ids),
                offered_pages=0,
                reason="not_stored",
            )
    return upstream(queue, decode_req, kv_indices, page_size, *args, **kwargs)


def _move_transferred_with_outcomes(
    upstream: Callable, queue: DecodeTransferQueue, *args, **kwargs
):
    """Wraps ``DecodeTransferQueue.move_transferred_with_outcomes``: close the
    offers of the requests that left the queue in this step, on every rank."""
    result = upstream(queue, *args, **kwargs)
    _extension(queue.tree_cache).source.close_departed_offers()
    return result


def _resolve_deferred_releases(upstream: Callable, queue: DecodeTransferQueue) -> Any:
    """Wraps ``DecodeTransferQueue.resolve_deferred_releases``, run every
    decode iteration on every rank: drive the decode's end."""
    result = upstream(queue)
    extension = _extension(queue.tree_cache)
    extension.source.settle_offers()
    extension.landing.advance()
    return result


def _has_pending_deferred_releases(
    upstream: Callable, queue: DecodeTransferQueue
) -> bool:
    """Wraps ``DecodeTransferQueue.has_pending_deferred_releases``: offered
    and landing pages sit outside the tree by design too."""
    return upstream(queue) or _holds_host_pages_outside_tree(
        _extension(queue.tree_cache)
    )


def _holds_pages_outside_tree(scheduler: Any) -> bool:
    if scheduler.disaggregation_mode == DisaggregationMode.PREFILL:
        return _holds_host_pages_outside_tree(_extension(scheduler.tree_cache))
    if scheduler.disaggregation_mode == DisaggregationMode.DECODE:
        return scheduler.disagg_decode_transfer_queue.has_pending_deferred_releases()
    return False


def _is_fully_idle(
    upstream: Callable,
    scheduler: Any,
    for_health_check: bool = False,
    ignore_waiting: bool = False,
) -> bool:
    """Wraps ``Scheduler.is_fully_idle``: an engine that owns pages outside
    its tree is not idle, so a cache flush is refused and retried instead of
    pulling pages from under a peer's read. A health check asks whether a
    request is running, which those pages do not tell."""
    idle = upstream(
        scheduler, for_health_check=for_health_check, ignore_waiting=ignore_waiting
    )
    if not idle or for_health_check:
        return idle
    return not _holds_pages_outside_tree(scheduler)


# Scheduler steps given to transfers in flight before a memory release: the
# transfer deadline (60 s) at 50 ms a step.
_RELEASE_SETTLE_STEPS = 1200


def _release_memory_occupation_weights(upstream: Callable, updater: Any, recv_req: Any):
    """Wraps ``SchedulerWeightUpdaterManager.release_memory_occupation``,
    which asserts an idle engine: first let the transfers in flight settle, in
    step on every rank."""
    scheduler = updater.scheduler
    for _ in range(_RELEASE_SETTLE_STEPS):
        if not _holds_pages_outside_tree(scheduler):
            break
        _settle_host_transfers(_extension(scheduler.tree_cache))
        time.sleep(0.05)
    return upstream(updater, recv_req)


def _evict_device_leaf(upstream: Callable, cache: Any, node_id: Any, tracker: Any):
    """Wraps ``UnifiedRadixCache._evict_device_leaf``: skip a node id the
    walk deleted earlier in the same walk, and keep an unbacked leaf on the
    device while its deletion would orphan a host-only child. A decode that
    serves from its chips frees the leaf where a write-back cache would copy
    it to host RAM first."""
    if deletion_orphans_host_only_child(cache, node_id) in (None, True):
        return None
    if _serves_from_chips(cache):
        return drop_device_leaf(cache, node_id, tracker)
    return upstream(cache, node_id, tracker)


def _checkpoint(upstream, cache, req, **kwargs):
    """Wraps ``UnifiedRadixCache.checkpoint``: route the request's leaf to
    the decode that served it."""
    result = upstream(cache, req, **kwargs)
    extension = _extension(cache)
    if isinstance(
        extension, (PrefillDramOffloadExtension, PipelinePrefillOffloadExtension)
    ):
        extension.push.track_host_leaf(req)
        if isinstance(extension, PipelinePrefillOffloadExtension):
            extension.recall.note_admitted(req)
            if extension.service is not None:
                extension.service.checkpoint(req)
        tracer = extension.push._tracer
        if isinstance(tracer, offload_trace.Tracer) and not getattr(
            req, "_pd_offload_admit_traced", False
        ):
            # The first checkpoint of an admitted request: what it was served
            # from, which is what the engine's cached-token metric counts. A
            # prefix can arrive between bootstrap and admission (a request of
            # the same document that ran first), and a request can be
            # aborted in between.
            req._pd_offload_admit_traced = True
            tracer.emit(
                "admit",
                room=req.bootstrap_room,
                sid=offload_trace.sid(req.origin_input_ids),
                prompt=len(req.origin_input_ids),
                device=req.cached_tokens_device,
                host=req.cached_tokens_host,
            )
    return result


def _reset_cache(upstream, cache):
    """Wraps ``UnifiedRadixCache.reset``: let go of every page held outside
    the tree first."""
    extension = _extension(cache)
    if extension is not None:
        _release_all(extension)
        for traced_cache, _, tracer in _traced_prefills:
            if traced_cache is cache:
                tracer.reset()
    return upstream(cache)


def _evict_host_leaf(upstream: Callable, core: Any, node: Any, *args, **kwargs):
    """Wraps ``UnifiedTreeCore._evict_host_leaf``: count, on a pipeline stage,
    whether the decode holds what host eviction takes."""
    push = _stage_pushes.get(core)
    if push is not None:
        push.note_host_eviction(node)
    return upstream(core, node, *args, **kwargs)


def _traced_prefill(core: Any) -> Optional[tuple]:
    for traced in _traced_prefills:
        if traced[0].tree_core is core:
            return traced
    return None


def _trace_evict_host_leaf(upstream: Callable, core: Any, node: Any, *args, **kwargs):
    """Wraps ``UnifiedTreeCore._evict_host_leaf``, with the trace only: host
    eviction takes the end of a path, the sole copy of those tokens here."""
    traced = _traced_prefill(core)
    if traced is None:
        return upstream(core, node, *args, **kwargs)
    cache, push, tracer = traced
    path = traced_path(cache, node)
    result = upstream(core, node, *args, **kwargs)
    tracer.host_evicted(
        sid=path["sid"],
        before=path["len"],
        after=path["len"] - len(node.key),
        # Whether a decode is known for the session, and how much of it that
        # decode stored, so whether these tokens can come back.
        tracked=node in push._routes,
        stored_len=tracer.stored.get(path["sid"], 0),
        # Host eviction skips the paths the pushes in flight keep locked.
        pushes_inflight=len(push._pushes),
        pinned=sum(p.tokens for p in push._pushes.values()),
    )
    return result


def _trace_drop_subtree_no_host(
    upstream: Callable, cache: Any, node_id: Any, *args, **kwargs
):
    """Wraps ``UnifiedRadixCache._drop_subtree_no_host``, with the trace
    only: a write-back found no host room for a device leaf."""
    traced = _traced_prefill(cache.tree_core)
    if traced is None:
        return upstream(cache, node_id, *args, **kwargs)
    _, push, tracer = traced
    path = traced_path(cache, cache.tree_core.node_by_id(node_id))
    dropped = upstream(cache, node_id, *args, **kwargs)
    tracer.emit(
        "device_drop" if dropped else "device_drop_declined",
        **path,
        stored_len=tracer.stored.get(path["sid"], 0),
        host_free=cache.cache_controller.mem_pool_host.available_size(),
        pushes_inflight=len(push._pushes),
        pinned=sum(p.tokens for p in push._pushes.values()),
    )
    return dropped


def trace_patch_targets() -> tuple[tuple[Any, str, Callable], ...]:
    """The wrappers of core the trace adds; installed with the trace only."""
    from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeCore

    return (
        (UnifiedTreeCore, "_evict_host_leaf", _trace_evict_host_leaf),
        (UnifiedRadixCache, "_drop_subtree_no_host", _trace_drop_subtree_no_host),
    )


def _patch_targets() -> tuple[tuple[Any, str, Callable], ...]:
    # Imported here: these modules are heavy and installs run early.
    from sglang.srt.disaggregation.prefill import PrefillBootstrapQueue
    from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeCore
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.managers.schedule_policy import SchedulePolicy
    from sglang.srt.managers.scheduler_components.weight_updater import (
        SchedulerWeightUpdaterManager,
    )

    return (
        (SchedulePolicy, "calc_priority", _calc_priority),
        (UnifiedRadixCache, "reset", _reset_cache),
        (UnifiedRadixCache, "checkpoint", _checkpoint),
        (UnifiedRadixCache, "_evict_device_leaf", _evict_device_leaf),
        (UnifiedTreeCore, "_evict_host_leaf", _evict_host_leaf),
        (DecodePreallocQueue, "add", _decode_add),
        (DecodePreallocQueue, "_init_kv_manager", _decode_init_kv_manager),
        (DecodePreallocQueue, "_send_kv_metadata", _send_kv_metadata),
        (PrefillBootstrapQueue, "_init_kv_manager", _prefill_init_kv_manager),
        (PrefillBootstrapQueue, "move_bootstrapped", _move_bootstrapped),
        (
            Scheduler,
            "_pp_pd_get_prefill_transferred_ids",
            _get_prefill_transferred_ids,
        ),
        (
            PrefillBootstrapQueue,
            "release_memory_occupation",
            _release_memory_occupation,
        ),
        (Scheduler, "is_fully_idle", _is_fully_idle),
        (
            SchedulerWeightUpdaterManager,
            "release_memory_occupation",
            _release_memory_occupation_weights,
        ),
        (
            Scheduler,
            "_record_scheduler_state_for_paused_engine",
            _record_scheduler_state_for_paused_engine,
        ),
        (
            DecodeTransferQueue,
            "move_transferred_with_outcomes",
            _move_transferred_with_outcomes,
        ),
        (DecodeTransferQueue, "resolve_deferred_releases", _resolve_deferred_releases),
        (
            DecodeTransferQueue,
            "has_pending_deferred_releases",
            _has_pending_deferred_releases,
        ),
    )


def _wrap(owner: Any, name: str, impl: Callable) -> None:
    upstream = getattr(owner, name)

    @functools.wraps(upstream)
    def wrapper(*args, **kwargs):
        return impl(upstream, *args, **kwargs)

    setattr(owner, name, wrapper)


def install() -> None:
    global _is_installed
    if _is_installed:
        return
    _is_installed = True
    targets = _patch_targets()
    if tpu_envs.SGLANG_PD_OFFLOAD_TRACE.get():
        targets += trace_patch_targets()
    for owner, name, impl in targets:
        _wrap(owner, name, impl)
