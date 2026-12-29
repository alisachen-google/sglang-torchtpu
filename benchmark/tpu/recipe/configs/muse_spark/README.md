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

### Test transfer polling every other decode iteration

The scheduler normally polls the transfer queue and considers new
admissions on each iteration. Use the existing interval on **all decode
ranks** to compare that default with a poll every other iteration. Keep
the prefill configuration unchanged. Deferred releases, metadata and
destination publication, and retraction recovery still run on every
iteration. A newly ready row can wait until the next poll.

For a PP8 producer and TP8 decoder, render the two decoder configs from
the repository root. Start from the same profile and explicit overrides
in both arms.

```sh
export MUSE_PD_PREFILL_TP8=1 MUSE_PD_PREFILL=pp MUSE_PD_PROFILE=8:4:64
recipe=benchmark.tpu.recipe.configs.muse_spark.agentic
base=${MUSE_PD_ARGS_JSON:-}
overlay=benchmark/tpu/recipe/configs/muse_spark/pd_decode_polling.json
candidate=$(python3 -c '
import json, sys
base = json.loads(sys.argv[1] or "{}")
with open(sys.argv[2]) as f:
    tuning = json.load(f)
if base.keys() & tuning.keys():
    sys.exit("Clear the decode polling override from the control")
print(json.dumps({**base, **tuning}))' "$base" "$overlay")
MUSE_PD_ARGS_JSON="$base" python3 -m "$recipe" decode 80 --dry-run
MUSE_PD_ARGS_JSON="$candidate" python3 -m "$recipe" decode 80 --dry-run
```

Check the startup arguments on each decoder. Start with a fixed request
sequence, real speculative acceptance, KV verification and identical
weights. Check retries, output tokens, delivered KV and transfer progress
under pressure. Compare time from the end of the main model to draft
submission, the full decode cycle, busy rows, TTFT and generated tokens
per serving chip. A lower poll count can also reduce utilization if
the decoder needs a steady stream of admissions. Restore the original
argument set on a fresh decoder to revert.
