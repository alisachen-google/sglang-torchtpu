# Muse Spark AgentX on one TPU v7 host

These files reproduce the Muse Spark Dec 2 AgentX TP8 sweep at concurrency 1,
4, 8, 16, 22 and 32 on one tpu7x 2x2x1 host (4 chips, 8 TensorCores, tp8).

| File | What it is |
| --- | --- |
| `agentx.py` | Profile table and `config_for(conc)`, on top of `agentx_base.py` and `server.py`. |
| `agentx_c<N>.py` | Server config of one swept point (`CONFIG = config_for(N)`). |
| `windowed_draft.py` | Writes the windowed DFlash2 draft directory (`is_hybrid_swa`, all-SWA pattern). |
| `run_agentx.sh` | Sweep driver: render, boot, replay with AIPerf, summarize, stop. |
| `agentx_summary.py` | Headline metrics from one AIPerf run. |

`agentx_base.py` is the single-session (cc=1, 256K) base; `agentic.py` is the
P/D-capable `get_config(concurrency, mode)` recipe. The EP megakernel single-host
AgentX recipe lives in `../muse_spark_ax/`.

## Per-concurrency config

All points: tp8, ep1 (TP mode), fp8 KV in `SEQ_ALONG_LANE`, 256-token pages,
`mem_fraction_static` 0.95, `prefill_chunk_share_min_tokens` 1024, DFlash2 draft
(windowed) on the experimental spec worker with acceptance pinned to the AgentX
golden length (`--eval` / `EVAL_ONLY=1` verifies for real).

| Conc | Running | Verify tokens | Simulated AL | Interval (adaptive) | Prefill chunk | `tpu_compile_bs` | `MK_MAX_ROWS` | Host KV (HiCache) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 2 | 8 | 4.05 | 128 | 4096 | 1-2 | - | ratio 2.0, write-back |
| 4 | 1 | 4 | 3.06 | 128 | 4096 | 1 | - | ratio 2.0, write-back |
| 8 | 2 | 4 | 3.06 | 128 | 4096 | 1-2 | - | ratio 2.0, write-back |
| 16 | 16 | 4 | 3.06 | 256 | 8192 | 1-12, 16 | 64 | 72 GB/rank (SWA 0.3), write-through, sessions |
| 22 | 16 | 4 | 3.06 | 256 (min-bs 6 -> 8) | 8192 | 1-12, 16 | 64 | 72 GB/rank (SWA 0.3), write-through, sessions |
| 32 | 20 | 4 | 3.06 | 64 (min-bs 6 -> 8) | 8192 | 1-20 | 80 | 72 GB/rank (SWA 0.3), write-through, sessions |

## Running

From the repo root, inside the TPU container image:

```bash
benchmark/tpu/recipe/configs/muse_spark/run_agentx.sh
```

Useful overrides:

| Variable | Default | Meaning |
| --- | --- | --- |
| `CONCS` | `1 4 8 16 22 32` | Concurrencies to sweep |
| `DURATION` | `3600` | Profiling seconds (AgentX requires >= 900) |
| `FAST` | `0` | `1`: 1200 s profiling, 1 warmup request per lane |
| `EVAL_ONLY` | `0` | `1`: verify for real (`agentx.py --eval`, strips simulated AL) |
| `MK_PREFILL` | `1` | `0`: disable megakernel prefill (`--no-mk-prefill`) |
| `MK_QBLOCK` | `256` | Block-256 requantized fp4 experts (`0` off) |
| `MOE_MODE` | `tp` | `ep`: EP8 experts on `decode/spep` and `prefill/spep` |
| `PRINT_ONLY` | `0` | `1`: render launch plan and AIPerf command without booting |

### One point by hand

```bash
python3 -m benchmark.tpu.recipe.configs.muse_spark.windowed_draft
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    python3 -m benchmark.tpu.launch_server --config recipe/configs/muse_spark/agentx_c22.py
```

### Testing 36 decode request rows with a running batch of 10

Use this experiment with one TP8 worker per decode, no data parallelism
and `MUSE_PD_PROFILE=10:4:64`. A running limit of 12 normally leaves room
for 12 + 24 requests. At 10 it leaves room for only 10 + 20. To keep 36
request rows, reserve 26 extra rows for the smaller batch. This keeps
the compiled batch sizes at 1 through 10. It does not raise the separate
transfer metadata limit.

For each **decode** process, merge the overlay into its existing arguments.
Keep the prefill settings unchanged. Run the same comparison with both
PP8 and SP+EP prefill.

```bash
export MUSE_PD_PROFILE=10:4:64
export MUSE_PD_ARGS_JSON="$(python3 - <<'PY'
import json, os
from pathlib import Path

path = Path("benchmark/tpu/recipe/configs/muse_spark/pd_decode_rows_c10.json")
args = json.loads(os.environ.get("MUSE_PD_ARGS_JSON") or "{}")
args.update(json.loads(path.read_text())["server_args"])
print(json.dumps(args))
PY
)"
```

Use a fresh process without the overlay for the control. Check the actual
Full and SWA pool sizes on startup. Extra rows can increase the window
budget and leave less memory for full attention. Check peak occupied rows,
backlog, P90 interactivity and throughput per serving chip. A larger table
can move the wait to another queue. Validate long-context recall before
running replay.
