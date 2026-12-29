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

### Testing a larger full-attention KV pool on TP8 decode

For Muse P/D, `pd_decode_window_1_32.json` is an experimental **decode-only**
overlay. It requests one sliding-window token per 32 full-attention tokens
instead of one per 16. The allocation still uses the same memory budget.
A larger full pool may keep more conversation prefixes on the decoder
between turns and reduce incoming KV traffic. The smaller window pool
has to serve both running and transferring requests.

Render the candidate with the existing launcher from the repository root.

```bash
overlay=benchmark/tpu/recipe/configs/muse_spark/pd_decode_window_1_32.json
MUSE_PD_PREFILL_TP8=1 MUSE_PD_PREFILL=pp MUSE_PD_PROFILE=14:4:64 \
MUSE_PD_ARGS_JSON="$(python3 -c 'import json,sys
print(json.dumps(json.load(open(sys.argv[1]))["server_args"]))' "$overlay")" \
python3 -m benchmark.tpu.recipe.configs.muse_spark.agentic decode 80 --dry-run
```

If the launch already sets `MUSE_PD_ARGS_JSON`, merge the one field into
the decode mapping. Leave prefill unchanged. For an SP+EP control use
`MUSE_PD_PREFILL=spep` with the same decode overlay. Keep the default
ratio on the baseline. Use identical request limits, draft precision,
transfer limits and host memory sizes.

This experiment targets the 256-token page, 2,047-token window and
at most 16 running requests per TP8 decoder. Check the actual pool
sizes after alignment, including the space needed by in-flight
transfers. Do not assume this setting fits a smaller KV budget.
Compare full and window peak usage, retractions, transfer pages per
completed request, prefix hits, P90 interactivity and both throughputs.
Count capped replies and verify outputs on real generation first.
