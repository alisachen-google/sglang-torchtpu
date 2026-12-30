"""Exercise the block worker's draft/commit split with real lattice sampling."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from sglang.test.ci.ci_register import register_cpu_ci

from sglang_tpu.experimental.models.dflash2 import sample_drafts
from sglang_tpu.experimental.speculative import block_spec_worker as block
from sglang_tpu.experimental.speculative.block_draft_worker import DraftStep
from sglang_tpu.experimental.speculative.chain_verifier import ChainVerifier

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

BS, K, VOCAB = 3, 4, 137


def setup_step(gamma=3, maps=2):
    worker = object.__new__(block.TpuBlockSpecWorker)
    worker.device = "cpu"
    worker._target_worker = SimpleNamespace(
        model_runner=SimpleNamespace(model_config=SimpleNamespace(vocab_size=VOCAB))
    )
    worker._draft_megakernel = worker._fused_kv_writer = True
    worker._step_kernel_max_bs = BS
    worker._rng_step = torch.tensor([13])
    worker._all_drafts = {BS: torch.full((BS,), gamma, dtype=torch.int32)}
    worker._greedy_sampling = {}
    worker._parity_steps_left = 0
    worker.num_verify_rows = worker._draft_block_width = gamma + 1
    worker._mask_token_id = 1
    bucket = block.BucketState(
        key=torch.arange(BS),
        state=block.SpecState(
            torch.tensor([3, 4, 0]), torch.tensor([20, 44, 0]), torch.tensor([1, 2, 0])
        ),
        live_mask=torch.tensor([True, True, False]),
        temperatures=torch.tensor([0.8, 1.0, 1.0]),
        top_ks=torch.tensor([VOCAB, 1, 1], dtype=torch.int32),
        top_ps=torch.tensor([0.95, 1.0, 1.0]),
        min_ps=torch.zeros(BS),
        need_top_p=True,
    )
    rng = torch.Generator().manual_seed(42)
    ids = torch.rand(BS, gamma, VOCAB, generator=rng).topk(K).indices
    scores = torch.randn(BS, gamma, K, K, generator=rng)
    args = (
        ids,
        scores,
        bucket.state.bonus_tokens,
        bucket.temperatures,
        bucket.top_ks,
        worker._rng_step,
        VOCAB,
    )
    tokens, logits, verify = sample_drafts(*args, dense=False)
    step = DraftStep(
        tuple(object() for _ in range(maps)),
        worker._rng_step + 1,
        tokens,
        ids,
        logits,
        verify,
    )
    worker._block_draft_worker = SimpleNamespace(
        kv_ring=None,
        full_to_swa=object() if maps == 2 else None,
        swa_ring_pool=None,
        draft_context=nullcontext,
        draft_step=Mock(return_value=step),
        window_plan=Mock(return_value=None),
    )
    plan = SimpleNamespace(verify_plan=object(), verify_plan_maps=maps)
    return worker, bucket, plan, step, args


@pytest.mark.parametrize("gamma,maps", [(3, 1), (7, 2)])
def test_filtered_step(gamma, maps):
    worker, bucket, plan, step, args = setup_step(gamma, maps)
    rows = worker.select_step_rows(bucket, plan)
    assert rows is step.rows[0]
    assert worker._step_swa_rows is (step.rows[1] if maps == 2 else None)
    assert worker._step_next_rng_step is step.next_rng_step
    draft = worker.draft(None, bucket, rows, plan)
    assert worker._step_draft_result is None
    assert draft.draft_candidates is None
    worker._block_draft_worker.draft_step.assert_called_once()
    expected = sample_drafts(*args, dense=True)
    torch.testing.assert_close(
        (draft.draft_tokens, draft.draft_logits, draft.verify_tokens),
        expected,
        rtol=0,
        atol=0,
    )
    assert torch.equal(
        draft.draft_logits.gather(-1, step.candidate_ids), step.candidate_logits
    )
    assert torch.isneginf(draft.draft_logits).sum() == BS * gamma * (VOCAB - K)
    target = SimpleNamespace(
        has_next_token_global_top_k=False,
        next_token_logits=torch.randn(
            BS * (gamma + 1), VOCAB, generator=torch.Generator().manual_seed(7)
        ),
    )
    assert not worker._can_fuse_commit(bucket)
    with patch.object(block.TpuSpecWorker, "_accept") as accept:
        worker._accept(bucket, draft, target)
        accept.assert_called_once_with(bucket, draft, target)
    assert worker._step_kv_fence_tail is None

    def verify(result):
        return ChainVerifier().accept(
            logits_output=target,
            draft_result=result,
            bucket=bucket,
            num_verify_rows=gamma + 1,
            rng_step=worker._rng_step,
            threshold_single=1.0,
            threshold_acc=1.0,
            block_verification=False,
        )

    reference = block.DraftResult(
        draft_tokens=expected[0],
        draft_logits=expected[1],
        num_verify_drafts=worker._all_drafts[BS],
        verify_tokens=expected[2],
    )

    def filter_cpu(probs, top_ks, top_ps, min_ps, **flags):
        # Replace only the TPU-only filter with a sort-based CPU reference.
        values, ids = probs.sort(descending=True)
        keep = torch.arange(VOCAB)[None, :] < top_ks[:, None]
        keep &= values.cumsum(-1) - values < top_ps[:, None]
        keep &= values >= min_ps[:, None] * values[:, :1]
        return torch.zeros_like(values).scatter(-1, ids, values * keep)

    with patch(
        "sglang_tpu.experimental.speculative.spec_ops.tpu_filter_probs", filter_cpu
    ):
        torch.testing.assert_close(verify(draft), verify(reference), rtol=0, atol=0)


@pytest.mark.parametrize("sampled", [False, True])
def test_existing_step_and_warmup(sampled):
    worker, _, plan, step, _ = setup_step()
    bucket = worker._padding_bucket(BS, sampled=sampled)
    assert worker._can_fuse_commit(bucket)
    with patch.object(block, "dense_logits", side_effect=AssertionError):
        rows = worker.select_step_rows(bucket, plan)
        result = worker.draft(None, bucket, rows, plan)
    assert result.draft_logits is None
    assert (result.draft_candidates is not None) == sampled
    worker._fused_kv_writer = False
    with (
        patch.object(block, "warmup_compiled_op") as warm,
        patch.object(block.TpuSpecVerifyInput, "idle", return_value=plan),
        patch.object(block.TpuBlockSpecWorker, "verify_window_rows", 8),
    ):
        worker._warmup_step_bucket(BS, 2, sampled=sampled)
    if sampled:
        warm.assert_called_once_with(
            block.dense_logits, step.candidate_ids, step.candidate_logits, VOCAB
        )
    else:
        warm.assert_not_called()
    assert worker._step_draft_result is None


@pytest.mark.parametrize("enabled,limit", [(True, BS - 1), (False, BS)])
def test_fallback_clears_stale_state(enabled, limit):
    worker, bucket, plan, step, _ = setup_step()
    worker._step_kernel_max_bs = limit
    worker._draft_megakernel = enabled
    worker._step_draft_result = worker._step_kv_fence_tail = object()
    with patch.object(block, "select_block_step") as select:
        select.return_value = SimpleNamespace(
            rows=step.rows, draft_inputs=object(), next_rng_step=step.next_rng_step
        )
        assert worker.select_step_rows(bucket, plan) is step.rows[0]
    worker._block_draft_worker.draft_step.assert_not_called()
    assert worker._step_draft_result is worker._step_kv_fence_tail is None
