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

### Plan a decode KV pool change from a measured run

On a TPU decode worker with separate, ratio-sized FULL and sliding-window
pools, the window can have spare capacity while long FULL prefixes are
evicted between turns. The following command compares proposed ratios
without changing the launch. Supply aligned capacities from one rank and
per-token bytes summed across all layers on that rank. Include draft KV
when it shares a pool's lifetime.

```bash
python3 -m benchmark.tpu.plan_decode_window \
  --full-tokens 6614784 --window-tokens 411648 \
  --page-size 256 --full-bytes 4096 --window-bytes 14336 \
  --min-window-tokens "$((2 * 59136))" 1/32 1/48 1/64 1/80
```

Here 59,136 was the largest sampled window occupancy, excluding free
and evictable pages. The example sets aside twice that much for bursts.
Choose the floor for your admission limit, transfer slots, window length
and draft settings. Recheck the peak when these change. Sampled occupancy
can miss short bursts.

The tool spends only the bytes in the observed pools, rounds FULL down
to pages and SWA down to groups of eight pages, and proposes the candidate
with the most FULL capacity above the window floor. A null
`decode_overlay` means none qualifies. Exclude configurations with fixed
pool caps, unified memory, separate per-request window rings or extra
per-stage allocations from this calculation.

For an A/B test, merge the non-null overlay into the decode worker's
`MUSE_PD_ARGS_JSON`. Keep prefill, weights and KV precision fixed. Check
the allocator's reported sizes, live SWA demand, admission stalls,
retractions, transfer volume and repeated outputs before a serving run.
The estimate alone cannot establish a speedup.
