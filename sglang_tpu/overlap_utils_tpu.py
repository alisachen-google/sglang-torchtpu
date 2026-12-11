"""TPU device acceptance and FutureMap gather operations."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

import msgspec
import torch

from sglang_tpu.experimental import (
    get_host_batch_padder,
    is_experimental_chain,
    is_experimental_spec_worker,
    uses_host_batch,
)

# SGLANG_TPU_SPEC_DEFER_RELAY_STORES=1: a block-draft TpuSpecWorker (DFlash, DSpark)
# decode step leaves its FutureMap stores (new_seq_lens, bonus tokens) pending, and
# the next step of the unchanged batch takes both tensors directly, with no store
# and no gather. Anything else that reads or writes the relay stores them first.
# Read once; off keeps every publish and stash an immediate store.
_DEFER_RELAY_STORES = os.environ.get("SGLANG_TPU_SPEC_DEFER_RELAY_STORES") == "1"

if TYPE_CHECKING:
    from sglang.srt.managers.overlap_utils import FutureMap
    from sglang.srt.managers.schedule_batch import ScheduleBatch


def _select_device_accept_cache_locs(
    candidate_locs: torch.Tensor,
    accept_lens: torch.Tensor,
    width: int,
) -> torch.Tensor:
    bs = accept_lens.shape[0]
    offsets = torch.arange(width, device=candidate_locs.device, dtype=torch.int64)
    cols = accept_lens.to(torch.int64)[:, None] - 1 + offsets[None, :]
    rows = torch.arange(bs, device=candidate_locs.device, dtype=torch.int64)[:, None]
    return candidate_locs[rows, cols]


def device_accept_resolved_tpu(future_map: FutureMap, batch: ScheduleBatch) -> bool:
    """True if resolve_seq_lens_cpu already resolved this batch's spec extras
    on device, so _resolve_spec_extras has nothing left to do."""
    draft_input = batch.spec_info
    if _is_host_padded(draft_input) and draft_input.tpu_relay_resolved:
        # _resolve_host_relay_handoff: the bonus tokens are the draft's own.
        draft_input.tpu_relay_resolved = False
        return True
    return (
        # Only the EAGLE relay (need_topk) has a selected window field.
        future_map.need_topk
        and draft_input is not None
        and draft_input.device_accept_selected_cache_locs is not None
    )


def resolve_spec_extras_tpu(future_map: FutureMap, batch: ScheduleBatch) -> bool:
    draft_input = batch.spec_info
    if not future_map.need_topk or draft_input is None:
        return False
    assert draft_input.device_accept_selected_cache_locs is None, (
        "device accept routing resolves once per prepared batch"
    )
    indices = draft_input.future_indices
    candidate_locs = draft_input.device_accept_candidate_locs
    accept_lens = draft_input.accept_lens_device
    if (
        indices is None
        or indices.shape[0] == 0
        or candidate_locs is None
        or accept_lens is None
        or future_map.draft_probs_buf is not None
        or draft_input.future_dsa_topk_indices_available
    ):
        return False

    assert candidate_locs.ndim == 2 and candidate_locs.shape[0] == indices.shape[0], (
        "candidate cache locations must match future rows"
    )
    assert accept_lens.shape == (indices.shape[0],), (
        "acceptance lengths must match future rows"
    )
    assert candidate_locs.shape[1] >= 3 and candidate_locs.shape[1] % 2 == 1, (
        "candidate cache window must have width 2 * verify_width - 1"
    )

    hidden_buf = future_map.hidden_states_buf if future_map.need_hidden_states else None
    width = (candidate_locs.shape[1] + 1) // 2
    from sglang.srt.speculative.spec_utils import gather_spec_extras_func

    probs, topk, bonus, hidden = gather_spec_extras_func(
        indices,
        future_map.topk_p_buf,
        future_map.topk_index_buf,
        future_map.output_tokens_buf,
        hidden_buf,
    )
    selected = _select_device_accept_cache_locs(candidate_locs, accept_lens, width)
    draft_input.topk_p = probs
    draft_input.topk_index = topk
    draft_input.bonus_tokens = bonus
    if hidden is not None:
        draft_input.hidden_states = hidden
    draft_input.device_accept_selected_cache_locs = selected
    draft_input.dsa_topk_indices = None

    from sglang.srt.managers.overlap_utils import (
        _DEBUG_ASSERT,
        _assert_nonneg_and_invalidate,
    )

    if _DEBUG_ASSERT:
        _assert_nonneg_and_invalidate(bonus, future_map.output_tokens_buf, indices)
    return True


class DirectHandoff(msgspec.Struct, frozen=True):
    indices: torch.Tensor
    payload: Any
    seq_lens: torch.Tensor
    # A host-relay publish skipped its new_seq_lens store; the flush writes it.
    publish_deferred: bool = False


class PublishedSeqLens(msgspec.Struct, frozen=True):
    indices: torch.Tensor
    seq_lens: torch.Tensor
    # False while a deferred publish has not written new_seq_lens_buf yet.
    stored: bool = True


def publish_tpu(
    future_map: FutureMap, indices: torch.Tensor, new_seq_lens: torch.Tensor
) -> None:
    # The overlap forward publishes, then stashes the same indices object;
    # stash_tpu pairs the two so the next step can skip the seq_lens gather.
    future_map.tpu_published_seq_lens = PublishedSeqLens(
        indices=indices, seq_lens=new_seq_lens
    )


def _relays_host_padded(future_map: FutureMap) -> bool:
    """A block-draft TpuSpecWorker serves this process and relays only the
    bonus token and the length (SGLANG_TPU_SPEC_DEFER_RELAY_STORES)."""
    if not _DEFER_RELAY_STORES:
        return False
    # Local import: core modules import this one.
    from sglang.srt.layers.dp_attention import is_dp_attention_enabled

    return (
        get_host_batch_padder() is not None
        # DFlash / DSpark on TpuBlockSpecWorker. The chain worker (MTP, EAGLE3)
        # keeps its own deferral (tpu_deferred_future_map).
        and is_experimental_spec_worker(future_map.spec_algo)
        # A DP rank's shared bucket can move under an unchanged batch, which
        # re-pads the relayed rows; keep those on the stored relay.
        and not is_dp_attention_enabled()
        and future_map._relay is None
        and not future_map.need_topk
        and not future_map.need_hidden_states
        and not future_map.needs_confidence_relay
        and future_map.draft_probs_buf is None
        and future_map.dsa_topk_indices_buf is None
    )


def _stored_as_is(buf: torch.Tensor, values: torch.Tensor | None) -> bool:
    """Whether values already are what a gather of their rows from buf returns."""
    return (
        values is not None
        and values.dtype == buf.dtype
        and values.device == buf.device
        and values.dim() == 1
    )


def publish_deferred_tpu(
    future_map: FutureMap,
    indices: torch.Tensor,
    new_seq_lens: torch.Tensor,
    confidence: torch.Tensor | None,
) -> bool:
    """Record a host-relay publish without its store; the paired stash or a flush writes it.

    The next step of an unchanged batch reads new_seq_lens directly
    (resolve_direct_handoff_tpu), so the store and its gather are two launches
    no one needs. Returns True when the store was deferred.
    """
    # DP idle: FutureMap.publish stores nothing either.
    if indices.shape[0] == 0:
        return False
    # Any earlier pending rows land before this generation's, deferred or not.
    _flush_host_relay(future_map)
    if (
        confidence is not None
        or not _relays_host_padded(future_map)
        or not _stored_as_is(future_map.new_seq_lens_buf, new_seq_lens)
        or new_seq_lens.shape[0] != indices.shape[0]
    ):
        return False
    # FutureMap.publish's fence: resolve waits on it before reading lengths.
    if future_map.publish_ready is None:
        future_map.publish_ready = torch.get_device_module(future_map.device).Event()
    future_map.publish_ready.record()
    future_map._publish_fresh = True
    future_map.tpu_published_seq_lens = PublishedSeqLens(
        indices=indices, seq_lens=new_seq_lens, stored=False
    )
    return True


def _store_published(future_map: FutureMap, published: PublishedSeqLens) -> None:
    future_map._store(
        future_map.new_seq_lens_buf,
        published.indices,
        published.seq_lens.to(future_map.new_seq_lens_buf.dtype),
    )


def _store_unpaired_publish(future_map: FutureMap) -> None:
    """Write a deferred publish no stash has paired with yet."""
    published = future_map.tpu_published_seq_lens
    if published is not None and not published.stored:
        _store_published(future_map, published)
        future_map.tpu_published_seq_lens = PublishedSeqLens(
            indices=published.indices, seq_lens=published.seq_lens
        )


def _flush_host_relay(future_map: FutureMap) -> None:
    """Store whatever a deferred host-relay publish or its stash left pending."""
    _store_unpaired_publish(future_map)
    pending = future_map.tpu_direct_handoff
    if pending is not None and pending.publish_deferred:
        flush_direct_handoff_tpu(future_map)


def flush_direct_handoff_tpu(future_map: FutureMap) -> None:
    _store_unpaired_publish(future_map)
    pending = future_map.tpu_direct_handoff
    if pending is None:
        return
    # Clear before calling the normal store path, which also checks for a flush.
    future_map.tpu_direct_handoff = None
    if pending.publish_deferred:
        _store_published(
            future_map,
            PublishedSeqLens(indices=pending.indices, seq_lens=pending.seq_lens),
        )
    future_map.stash(pending.indices, pending.payload)


def stash_tpu(future_map: FutureMap, indices: torch.Tensor, payload: Any) -> bool:
    """Flush any pending handoff, then defer this store when the next step can
    consume the payload directly. Returns True when the store was deferred.

    EAGLE3 top-k-1 payloads, and with SGLANG_TPU_SPEC_DEFER_RELAY_STORES a block
    worker's bonus-token-only payloads, stashed right after their publish qualify.
    """
    # Take the publish before flushing: the flush re-enters stash and must fall
    # through to the normal store.
    published = future_map.tpu_published_seq_lens
    future_map.tpu_published_seq_lens = None
    # A different batch may still need rows from the previous pending result.
    flush_direct_handoff_tpu(future_map)
    if published is not None and not published.stored:
        if (
            published.indices is indices
            and _bonus_only(payload)
            and _stored_as_is(future_map.output_tokens_buf, payload.bonus_tokens)
            and payload.bonus_tokens.shape[0] == indices.shape[0]
        ):
            future_map.tpu_direct_handoff = DirectHandoff(
                indices=indices,
                payload=payload,
                seq_lens=published.seq_lens,
                publish_deferred=True,
            )
            return True
        _store_published(future_map, published)
        return False
    # Only gate what the resolve step itself relies on. Anything about the next
    # batch (device acceptance, filtering, merging) is re-checked there, and a
    # mismatch just flushes the pending payload into the normal store.
    if (
        # No paired publish (prefill seed, beam tail slice): nothing to hand off.
        published is None
        or published.indices is not indices
        # Only the EAGLE3 topk-1 decode path keeps acceptance on device.
        or not future_map.spec_algo.is_eagle3()
        or payload.topk_index is None
        or payload.topk_index.shape[1] != 1
        # DP idle stub: an empty payload has nothing to relay.
        or indices.shape[0] == 0
        # Resolve copies these directly. Multi-layer EAGLE3 does not relay
        # hidden states, and draft probabilities are not carried at all.
        or payload.hidden_states is None
        or payload.draft_probs is not None
    ):
        return False
    future_map._maybe_init_forward_bufs(payload)
    future_map.tpu_direct_handoff = DirectHandoff(
        indices=indices, payload=payload, seq_lens=published.seq_lens
    )
    return True


def _bonus_only(payload: Any) -> bool:
    return (
        payload.bonus_tokens is not None
        and payload.topk_p is None
        and payload.topk_index is None
        and payload.hidden_states is None
        and payload.draft_probs is None
        and payload.dsa_topk_indices is None
        and payload.accept_tokens is None
        and payload.accept_lens is None
    )


def resolve_direct_handoff_tpu(future_map: FutureMap, batch: ScheduleBatch) -> bool:
    pending = future_map.tpu_direct_handoff
    if pending is None:
        # A deferred publish whose stash never came: the gather below needs its rows.
        _store_unpaired_publish(future_map)
        return False
    draft = batch.spec_info
    if pending.publish_deferred:
        return _resolve_host_relay_handoff(future_map, batch, pending)
    # filter_batch and merge_batch rebind future_indices and the draft tensors.
    # Never compare device values on the host; the payload tensors are the
    # draft's own, so identity also pins this generation.
    if (
        draft.future_indices is not pending.indices
        or draft.bonus_tokens is not pending.payload.bonus_tokens
        or draft.device_accept_candidate_locs is None
        or draft.accept_lens_device is None
        or draft.device_accept_candidate_locs.shape[0] != pending.indices.shape[0]
        or draft.future_dsa_topk_indices_available
    ):
        flush_direct_handoff_tpu(future_map)
        return False
    candidates = draft.device_accept_candidate_locs
    assert candidates.shape[1] >= 3 and candidates.shape[1] % 2 == 1
    draft.device_accept_selected_cache_locs = _select_device_accept_cache_locs(
        candidates, draft.accept_lens_device, (candidates.shape[1] + 1) // 2
    )
    draft.bonus_tokens = pending.payload.bonus_tokens.to(
        future_map.output_tokens_buf.dtype
    )
    draft.topk_p = pending.payload.topk_p.to(future_map.topk_p_buf.dtype)
    draft.topk_index = pending.payload.topk_index.to(future_map.topk_index_buf.dtype)
    draft.hidden_states = pending.payload.hidden_states.to(
        future_map.hidden_states_buf.dtype
    )
    batch.seq_lens = pending.seq_lens.to(future_map.new_seq_lens_buf.dtype)
    # All rows were consumed in order. The batch now owns these references;
    # subsequent filtered/merged generations use their own pending payload.
    future_map.tpu_direct_handoff = None
    return True


def resolve_device_accept_seq_lens_tpu(
    future_map: FutureMap, batch: ScheduleBatch
) -> bool:
    if resolve_direct_handoff_tpu(future_map, batch):
        return True
    if uses_host_batch(batch) and _keeps_committed_host_lens(batch.spec_info):
        # The verify window was planned from the committed host lengths; reading
        # the published lengths back would reintroduce the sync it avoids.
        if (
            is_experimental_chain(future_map.spec_algo)
            and not future_map.need_topk
            and not future_map.need_hidden_states
            and batch.seq_lens_cpu is not None
        ):
            # Defer both FutureMap gathers (seq_lens + bonus_tokens) so
            # _bucket_state executes them fused with padding at [padded_bs].
            batch.spec_info.tpu_deferred_future_map = future_map
            future_map.tpu_handed_off_draft = batch.spec_info
            batch.seq_lens = batch.seq_lens_cpu
            return True
        batch.seq_lens = future_map.new_seq_lens_buf[batch.spec_info.future_indices]
        return True
    # Candidate locations gate device routing. This also resolves the spec
    # extras relay, so FutureMap._resolve_spec_extras only checks
    # device_accept_resolved_tpu afterwards.
    if not resolve_spec_extras_tpu(future_map, batch):
        return False
    batch.seq_lens = future_map.new_seq_lens_buf[batch.spec_info.future_indices]
    return True


def _resolve_host_relay_handoff(
    future_map: FutureMap, batch: ScheduleBatch, pending: DirectHandoff
) -> bool:
    """Hand an unchanged host-padded batch the previous step's lengths and bonus tokens.

    It replaces exactly the committed-host-lengths branch of
    resolve_device_accept_seq_lens_tpu (the new_seq_lens gather) and
    FutureMap._resolve_spec_extras' bonus-token gather; any other batch gets
    both rows stored first and takes the stored relay.
    """
    draft = batch.spec_info
    # filter_batch / merge_batch rebind future_indices; identity pins the generation.
    if (
        not uses_host_batch(batch)
        or not _keeps_committed_host_lens(draft)
        or draft.future_indices is not pending.indices
        or draft.bonus_tokens is not pending.payload.bonus_tokens
    ):
        flush_direct_handoff_tpu(future_map)
        return False
    batch.seq_lens = pending.seq_lens
    future_map.tpu_direct_handoff = None
    # _resolve_spec_extras: the bonus tokens are already the draft's own.
    draft.tpu_relay_resolved = True
    return True


def _is_host_padded(spec_info: Any) -> bool:
    # Local import: the experimental worker imports this module.
    from sglang_tpu.experimental.speculative.draft_info import HostPaddedDraftInput

    return isinstance(spec_info, HostPaddedDraftInput)


def _keeps_committed_host_lens(spec_info: Any) -> bool:
    # Local import: the experimental worker imports this module.
    from sglang_tpu.experimental.speculative.draft_info import HostPaddedDraftInput

    return (
        isinstance(spec_info, HostPaddedDraftInput)
        and spec_info.tpu_host_seq_lens_is_committed
    )
