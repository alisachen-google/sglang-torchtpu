# SPDX-License-Identifier: Apache-2.0
"""Step time of the Muse Spark decode megakernel on one 2x2x1 host, without a server.

Random weights at the real per-device geometry (the layouts of test_muse_megakernel_numerics.py),
a reduced layer count with the serving share of full-attention layers, and KV pools that give
every request a long cached context. Run one process per device, with the serving decode's
environment exported first (the megakernel reads its plan from it):

    eval $(python3 -m torch.tpu.distributed)
    export TORCH_TPU_TOPOLOGY TORCH_TPU_SLICEBUILDER_ADDRESSES WORLD_SIZE
    torchrun --nproc_per_node="$WORLD_SIZE" test/manual/tpu/bench_muse_megakernel_step.py \
        --cases 6x8@150000 20x8@150000 --layers 8 --global-layers 1,5 --steps 20

A case is <requests>x<rows per request>@<cached tokens per request>. Rank 0 prints one MK_BENCH
line per case: wall time per step (median, min, p90) of the compiled megakernel call, and the
same scaled to 62 layers. Wall time includes the host dispatch of one compiled call; the
first --warmup calls (compile, first DMA) are dropped.
"""

import argparse
import importlib.util
import json
import os
import statistics
import time

import msgspec
import torch
import torch.distributed as dist

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "mk_numerics", os.path.join(_HERE, "test_muse_megakernel_numerics.py")
)
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)

SERVING_LAYERS = 62
# cached K/V generated once per layer and repeated: the timing does not depend on the values
_SEED_PAGES = 64


def parse_case(s: str) -> "T.Case":
    shape, ctx = s.split("@")
    n_req, q = (int(x) for x in shape.split("x"))
    return T.Case(f"bench_{n_req}x{q}_{ctx}", "sal_fp8", n_req, q, (int(ctx),) * n_req)


def pools(runner, case, st) -> list:
    out = []
    for l in range(runner.n_layers):
        pages = T.n_pool_pages(case, st, l, runner.global_layers)
        seed = T.pool_layout(
            T.kv_logical(case, l, runner.rank, min(pages, _SEED_PAGES)), case.kv
        )
        reps = -(-pages // seed.shape[0])
        out.append(seed.repeat(reps, 1, 1, 1, 1)[:pages].contiguous().to(runner.device))
    return out


def bench(runner, case, expert_group: int, steps: int, warmup: int, overrides: dict, xprof_dir: str = ""):
    st = T.step_inputs(case)
    kv = pools(runner, case, st)
    runner.overrides = dict(overrides)
    experts = runner.experts(expert_group)
    d = runner.device
    meta = torch.tensor([st.n_live, runner.rank], dtype=torch.int32, device=d)
    op = torch.ops.sglang_tpu_pallas.muse_megakernel
    capture = []

    def run(meta, pos, pf, psw, emb, weights, experts, kv):
        return op(meta, pos, pf, psw, emb, weights, experts, kv, case.q, case.n_req, capture)

    torch._dynamo.reset()
    compiled = torch.compile(run, fullgraph=True, dynamic=False)
    args = (meta, st.pos.to(d), st.pf.to(d), st.psw.to(d), st.emb.to(d), runner.weights, experts, kv)
    times = []
    t_compile = time.perf_counter()
    for i in range(warmup + steps):
        dist.barrier()
        t0 = time.perf_counter()
        hid = compiled(*args)[0]
        # one scalar back to the host: the call has finished on this rank's device
        float(hid[0, 0].float().item())
        times.append(time.perf_counter() - t0)
        if i == 0:
            t_compile = time.perf_counter() - t_compile
    if xprof_dir:
        # every rank runs the traced steps; only rank 0 records them
        from pathlib import Path

        from sglang_tpu.profiler import start_tpu_profile, stop_tpu_profile

        dist.barrier()
        trace = start_tpu_profile(output_dir=Path(xprof_dir) / case.name, with_cpu=False) if runner.rank == 0 else None
        for _ in range(3):
            dist.barrier()
            float(compiled(*args)[0][0, 0].float().item())
        if trace is not None:
            stop_tpu_profile(trace)
    t = sorted(times[warmup:])
    cfg = getattr(runner, "last_cfg", None)
    return {
        "case": case.name,
        "rows": st.rows,
        "layers": runner.n_layers,
        "global_layers": len(runner.global_layers),
        "step_ms_median": round(statistics.median(t) * 1e3, 3),
        "step_ms_min": round(t[0] * 1e3, 3),
        "step_ms_p90": round(t[int(len(t) * 0.9) - 1] * 1e3, 3),
        "scaled_62_layers_ms": round(statistics.median(t) * 1e3 * SERVING_LAYERS / runner.n_layers, 2),
        "first_call_s": round(t_compile, 1),
        # False: the program came from the compile cache, so --cfg overrides were NOT applied
        "traced": cfg is not None,
        "overrides": {k: str(v) for k, v in overrides.items()},
        # the plan fields that decide the attention and expert paths
        "cfg": {
            k: getattr(cfg, k)
            for k in (cfg.__struct_fields__ if cfg is not None else ())
            if k.startswith(("attn_", "kv_", "ex_", "expert_", "row_tile", "tiled_", "chunk_", "fp4_"))
            and isinstance(getattr(cfg, k), (bool, int, float, str))
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="+", required=True)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--global-layers", default="1,5")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--expert-group", type=int, default=2)
    ap.add_argument("--max-position", type=int, default=1048576)
    # MKConfig overrides, as the numerics test's --base-cfg (name=value)
    ap.add_argument("--cfg", nargs="*", default=[])
    # after the timed steps, record 3 more on rank 0 as an xprof trace under <dir>/<case>
    ap.add_argument("--xprof-dir", default="")
    args = ap.parse_args()

    dist.init_process_group(backend="tpu_dist")
    rank = dist.get_rank()
    if dist.get_world_size() != T.TP:
        raise RuntimeError(f"needs {T.TP} processes, got {dist.get_world_size()}")
    torch.set_num_threads(max(1, (os.cpu_count() or 8) // T.TP))
    torch._dynamo.config.cache_size_limit = 256
    from sglang_tpu.muse_megakernel import kernel as K
    from sglang_tpu.muse_megakernel import ops

    cases = [parse_case(c) for c in args.cases]
    overrides = dict(T._parse_flag(f) for f in args.cfg)
    global_layers = tuple(int(x) for x in args.global_layers.split(",") if x)
    max_position = max([args.max_position] + [T.step_inputs(c).max_position for c in cases])
    t0 = time.time()
    runner = T._Runner(K, ops, args.layers, global_layers, rank, max_position)
    if rank == 0:
        print(f"MK_BENCH_SETUP weights {time.time() - t0:.1f}s", flush=True)
    for case in cases:
        dist.barrier()
        try:
            res = bench(runner, case, args.expert_group, args.steps, args.warmup, overrides, args.xprof_dir)
        except Exception as exc:  # a plan that does not compile must not hide the other cases
            if rank == 0:
                print("MK_BENCH_FAIL " + json.dumps({"case": case.name, "error": repr(exc)[:400]}), flush=True)
            raise
        if rank == 0:
            print("MK_BENCH " + json.dumps(res, default=str), flush=True)
    print(f"MK_BENCH_DONE rank={rank}", flush=True)


if __name__ == "__main__":
    main()
