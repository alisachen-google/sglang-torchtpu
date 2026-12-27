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

## PP8 long-context store trial

`pp8_long_store.json` is a **decode-only override** for the experimental
one-PP8-prefill, two-TP8-decode AgentX run at 96 concurrent clients. Apply it
to both decode hosts. Keep the standard recipe defaults for other workloads.
This profile assumes the integrated engine that releases completed decode
requests, PP stage partition `8,8,8,8,8,8,8,6`, a bf16 draft, 256-token
pages and an eight-page sliding window. The decode's own 6 GiB per-rank
HiCache is intentionally small. Do not use this profile for a decode that
retains finished requests.

On long replays a decoder can still hold a full prefix after the sliding
window that made it usable has been evicted. The profile gives each window
page 12 full pages. At the measured largest rank costs of 1 MiB per full
page and 7 MiB per window page, the store fits 59,424 full pages and 619
windows. The previous experiment at 72 GiB and 16 pages had 51,200 pages
and 400 windows. The setting is a budget on the largest rank. Seven ranks
use 3 MiB per window page and one uses 7 MiB, so the new page buffers total
about 600 GiB per decode host before HiCache, model and runtime overhead.

From the repository root, preview the overlay on an existing PP decode
configuration. The subshell keeps these settings local and preserves unrelated
JSON overrides. Use the same merge in the decode launcher.

```bash
(
  set -eu
  store=benchmark/tpu/recipe/configs/muse_spark/pp8_long_store.json
  empty='{}'
  export MUSE_PD_PREFILL_TP8=1 MUSE_PD_PREFILL=pp
  args=$(jq -c --argjson old "${MUSE_PD_ARGS_JSON:-$empty}" '$old + .server_args' "$store")
  env_json=$(jq -c --argjson old "${MUSE_PD_ENV_JSON:-$empty}" '$old + .runtime_env' "$store")
  MUSE_PD_ARGS_JSON="$args" MUSE_PD_ENV_JSON="$env_json" \
    python3 -m benchmark.tpu.recipe.configs.muse_spark.agentic decode 96 --dry-run
)
```

Check the logged page and window counts on each decode, exercise real
host-to-device recall and verify output accuracy before benchmarking.
Monitor resident memory through a full hour. A short run can end before
the store fills. Measure actual PP0 new tokens and decode window misses
alongside client throughput and P90 interactivity.
