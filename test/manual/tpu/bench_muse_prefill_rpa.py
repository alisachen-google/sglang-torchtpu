# SPDX-License-Identifier: Apache-2.0
"""Call time of the Muse Spark PP prefill's global-attention kernel, without a server.

One layer of the batched ragged-paged-attention op as the PP8 prefill runs it (tp_size 1 per
stage: 128 query heads, 16 KV heads, head_dim 64, fp8 SEQ_ALONG_LANE KV pool, page 256): one
request, one chunk of query rows over a cached context. Random data; the serving prefill's
runtime environment is read from the recipe config (benchmark/tpu/recipe/configs/muse_spark/
agentic.py, role "prefill") and exported before sglang_tpu is imported, so the op compiles the
same variant (`RPAm-p256-b1-q256-k768-tr-spq-nm` at SGLANG_TPU_FORCE_RPA_PREFILL_BLOCKS=
256:32:768:2). Variables already in the environment win, which is how a variant is run:

    eval $(python3 -m torch.tpu.distributed)
    export TORCH_TPU_TOPOLOGY TORCH_TPU_SLICEBUILDER_ADDRESSES WORLD_SIZE
    SGLANG_TPU_FORCE_RPA_PREFILL_BLOCKS=128:32:768:2 \
    torchrun --nproc_per_node="$WORLD_SIZE" test/manual/tpu/bench_muse_prefill_rpa.py \
        --ctx 50000 172000 580000 --steps 12

Every process runs the same call on its own device at the same time (as the eight stages of the
pipeline do) and prints one `RPA_BENCH {...}` line per context: wall time per call (median, min,
p90). Wall time is the whole op: the kernel plus the q/k/v layout ops around it and one host
dispatch; --xprof-dir records 3 more calls on rank 0 to read the kernel alone.
One variant per job: a second run in the same container can reuse the compile cache.
"""

import argparse
import json
import os
import statistics
import sys
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


def _export_prefill_env() -> dict:
    """The prefill role's runtime env from the recipe; existing variables are kept."""
    from benchmark.tpu.recipe.configs.muse_spark import agentic

    cfg = None
    for conc in (48, 32, 64, 16):
        try:
            cfg = agentic.get_config(conc, "prefill")
            break
        except ValueError:
            continue
    if cfg is None:
        raise RuntimeError("no prefill config in agentic.py")
    applied = {}
    for k, v in cfg["runtime_env"].items():
        if v is None:
            continue
        os.environ.setdefault(k, str(v))
        if "RPA" in k or "KV" in k:
            applied[k] = os.environ[k]
    return applied


_ENV = _export_prefill_env()

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

Q_HEADS, KV_HEADS, HEAD_DIM, PAGE = 128, 16, 64, 256
_SEED_PAGES = 16


def _fp8(t: torch.Tensor, device) -> torch.Tensor:
    try:
        return t.to(torch.float8_e4m3fn).to(device)
    except Exception:
        return t.to(device).to(torch.float8_e4m3fn)


def bench(op, names, ctx: int, rows: int, seqs: int, pages_per_seq: int, sm_scale: float,
          steps: int, warmup: int, device, rank: int, xprof_dir: str) -> dict:
    g = torch.Generator().manual_seed(1234 + rank)
    kv_len = ctx + rows
    n_pages = -(-kv_len // PAGE)
    kv_packing = 4  # fp8: four head-dim elements per 32-bit word
    shape = (KV_HEADS * 2, HEAD_DIM // kv_packing, kv_packing, PAGE)
    seed = _fp8(torch.randn((_SEED_PAGES,) + shape, generator=g) * 0.25, device)
    reps = -(-(n_pages + 1) // _SEED_PAGES)
    kv_cache = seed.repeat(reps, 1, 1, 1, 1)[: n_pages + 1].contiguous()

    q = torch.randn(rows, Q_HEADS, HEAD_DIM, generator=g)
    q = (q / q.norm(dim=-1, keepdim=True)).to(torch.bfloat16).to(device)
    k = _fp8(torch.randn(rows, KV_HEADS, HEAD_DIM, generator=g) * 0.25, device)
    v = _fp8(torch.randn(rows, KV_HEADS, HEAD_DIM, generator=g) * 0.25, device)

    kv_lens = torch.zeros(seqs, dtype=torch.int32)
    kv_lens[0] = kv_len
    page_indices = torch.zeros(seqs * pages_per_seq, dtype=torch.int32)
    page_indices[:n_pages] = torch.arange(1, n_pages + 1, dtype=torch.int32)  # page 0: padding
    cu_q = torch.zeros(seqs + 1, dtype=torch.int32)
    cu_q[1:] = rows
    cu_kv = torch.arange(seqs + 1, dtype=torch.int32) * (pages_per_seq * PAGE)
    distribution = torch.tensor([0, 0, 1], dtype=torch.int32)  # batched RPA: one MIXED sequence
    meta = [t.to(device) for t in (kv_lens, page_indices, cu_q, cu_kv, distribution)]

    def run(q, k, v, kv_cache, kv_lens, page_indices, cu_q, cu_kv, distribution):
        return op(q, k, v, kv_cache, kv_lens, page_indices, cu_q, cu_kv, distribution,
                  None, sm_scale, None, None, 1.0, 1.0, 1, use_causal_mask=True, layer_idx=None)

    args = (q, k, v, kv_cache, *meta)
    fn, mode = run, "eager"
    if os.environ.get("RPA_BENCH_COMPILE", "1") == "1":
        torch._dynamo.reset()
        fn, mode = torch.compile(run, fullgraph=True, dynamic=False), "compiled"

    def call():
        out = fn(*args)
        float(out[0, 0, 0].float().item())  # one scalar back: the call finished on this device

    names.clear()
    t_first = time.perf_counter()
    try:
        dist.barrier()
        call()
    except Exception as exc:
        if mode == "eager":
            raise
        print(f"RPA_BENCH_NOTE rank={rank} torch.compile failed ({repr(exc)[:200]}); eager", flush=True)
        fn, mode = run, "eager"
        call()
    t_first = time.perf_counter() - t_first
    times = []
    for _ in range(warmup + steps - 1):
        dist.barrier()
        t0 = time.perf_counter()
        call()
        times.append(time.perf_counter() - t0)
    if xprof_dir:
        from pathlib import Path

        from sglang_tpu.profiler import start_tpu_profile, stop_tpu_profile

        dist.barrier()
        trace = start_tpu_profile(output_dir=Path(xprof_dir) / f"ctx{ctx}", with_cpu=False) if rank == 0 else None
        for _ in range(3):
            dist.barrier()
            call()
        if trace is not None:
            stop_tpu_profile(trace)
    overlap = {}
    if os.environ.get("RPA_BENCH_OVERLAP", "0") == "1":
        # Can a second program run on this device while the attention kernel does? A bf16
        # matmul loop (MXU work, as the MoE) is timed alone, then started from a second
        # thread together with the attention call: wall near max(a, b) means the device
        # overlaps programs, near a + b means it runs them one after the other.
        import threading

        a = torch.randn(8192, 4096, generator=g).to(torch.bfloat16).to(device)
        w = torch.randn(4096, 8192, generator=g).to(torch.bfloat16).to(device)

        def mm_once():
            return float((a @ w)[0, 0].float().item())

        for _ in range(3):
            mm_once()
        t0 = time.perf_counter()
        for _ in range(10):
            mm_once()
        t_mm1 = (time.perf_counter() - t0) / 10
        rpa_ms = statistics.median(times[max(0, warmup - 1):])
        reps = max(1, round(rpa_ms / t_mm1))

        def mm_loop():
            for _ in range(reps):
                mm_once()

        seq, both = [], []
        for _ in range(5):
            dist.barrier()
            t0 = time.perf_counter()
            mm_loop()
            t_mm = time.perf_counter() - t0
            t0 = time.perf_counter()
            call()
            seq.append((t_mm, time.perf_counter() - t0))
        err = ""
        for _ in range(5):
            dist.barrier()
            th = threading.Thread(target=mm_loop)
            t0 = time.perf_counter()
            th.start()
            try:
                call()
            except Exception as exc:  # the runtime may refuse a second thread
                err = repr(exc)[:200]
            th.join()
            both.append(time.perf_counter() - t0)
        overlap = {
            "mm_reps": reps,
            "mm_alone_ms": round(statistics.median(x[0] for x in seq) * 1e3, 2),
            "rpa_alone_ms": round(statistics.median(x[1] for x in seq) * 1e3, 2),
            "both_threads_ms": round(statistics.median(both) * 1e3, 2),
            "error": err,
        }
    t = sorted(times[max(0, warmup - 1):])
    med = statistics.median(t)
    flops = rows * 2 * 2 * Q_HEADS * HEAD_DIM * (ctx + rows / 2)  # QK + PV, causal within the chunk
    return {
        "rank": rank,
        "ctx": ctx,
        "rows": rows,
        "kernels": sorted(set(names)),
        "ms_median": round(med * 1e3, 2),
        "ms_min": round(t[0] * 1e3, 2),
        "ms_p90": round(t[max(0, int(len(t) * 0.9) - 1)] * 1e3, 2),
        "tflop_per_s": round(flops / med / 1e12, 1),
        "first_call_s": round(t_first, 1),
        "mode": mode,
        "overlap": overlap,
        "ablate": os.environ.get("SGLANG_TPU_RPA_ABLATE", ""),
        "blocks": os.environ.get("SGLANG_TPU_FORCE_RPA_PREFILL_BLOCKS", ""),
        "env": _ENV,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", nargs="+", type=int, required=True)
    ap.add_argument("--rows", type=int, default=4096)
    ap.add_argument("--seqs", type=int, default=1)
    ap.add_argument("--max-context", type=int, default=1048576)
    ap.add_argument("--sm-scale", type=float, default=0.125)
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--xprof-dir", default="")
    args = ap.parse_args()

    dist.init_process_group(backend="tpu_dist")
    rank = dist.get_rank()
    torch.set_num_threads(max(1, (os.cpu_count() or 8) // max(1, dist.get_world_size())))
    device = torch.device("tpu")

    from sglang_tpu.attention.pallas.batched_rpa import kernel as rpa_kernel
    from sglang_tpu.attention_pallas_rpa_base import _build_pallas_kernel_op
    from sglang_tpu.attention_pallas_rpa_batched import RPA_BATCHED_SPEC, kv_layout

    names: list = []
    orig_name = rpa_kernel.get_kernel_name

    def _name(cfgs):
        n = orig_name(cfgs)
        names.append(n)
        return n

    rpa_kernel.get_kernel_name = _name
    op = _build_pallas_kernel_op(RPA_BATCHED_SPEC)
    if rank == 0:
        print(f"RPA_BENCH_SETUP world={dist.get_world_size()} kv_layout={kv_layout()} env={json.dumps(_ENV)}", flush=True)
    pages_per_seq = -(-args.max_context // PAGE)
    for ctx in args.ctx:
        dist.barrier()
        try:
            res = bench(op, names, ctx, args.rows, args.seqs, pages_per_seq, args.sm_scale,
                        args.steps, args.warmup, device, rank, args.xprof_dir)
        except Exception as exc:
            print("RPA_BENCH_FAIL " + json.dumps({"rank": rank, "ctx": ctx, "error": repr(exc)[:600]}), flush=True)
            raise
        print("RPA_BENCH " + json.dumps(res, default=str), flush=True)
    print(f"RPA_BENCH_DONE rank={rank}", flush=True)


if __name__ == "__main__":
    main()
