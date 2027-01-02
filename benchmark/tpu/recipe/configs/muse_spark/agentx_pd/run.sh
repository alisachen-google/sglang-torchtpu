#!/usr/bin/env bash
# Launch the unmodified InferenceX client against one MiniLB and three workers.
set -eo pipefail
umask 077

fail() { echo "$1" >&2; exit 2; }
case "${1:-}" in
    pp8) export PREFILL_TP=1 PREFILL_PP_SIZE=8 PREFILL_EP=1 ;;
    spep) export PREFILL_TP=8 PREFILL_PP_SIZE=1 PREFILL_EP=8 ;;
    *) fail 'Choose pp8 or spep.' ;;
esac
[[ $# == 1 || ( $# == 2 && $2 == --print-command ) ]] || fail 'Unexpected arguments.'
: "${CLIENT_DIR:?Run prepare.sh with a new CLIENT_DIR first}"
: "${INFMAX_CONTAINER_WORKSPACE:?Set the InferenceX checkout path}"
: "${AIPERF_VENV:?Set the preinstalled AIPerf environment path}"
: "${CONC:?Set the lane count}"
[[ $CONC =~ ^[1-9][0-9]*$ ]] || fail 'Expected a positive lane count.'
for path in "$CLIENT_DIR" "$INFMAX_CONTAINER_WORKSPACE" "$AIPERF_VENV"; do
    [[ $path =~ ^/[a-zA-Z0-9_./-]+$ ]] || fail 'Use absolute paths without spaces or shell metacharacters.'
done
[[ -f "$CLIENT_DIR/prepared" ]] || fail 'Client preparation did not finish.'
for key in ROUTER_URL PREFILL_URL DECODE_A_URL DECODE_B_URL; do
    [[ ${!key:-} =~ ^http://([a-zA-Z0-9.-]+|\[[0-9a-fA-F:]+\]):[0-9]+$ ]] ||
        fail "Set $key to an HTTP origin with an explicit port."
done
[[ $ROUTER_URL == *:30000 && $PREFILL_URL == *:30001 &&
    $DECODE_A_URL == *:30002 && $DECODE_B_URL == *:30002 ]] || fail 'Use the Muse 1P2D ports.'
[[ $DECODE_A_URL != "$DECODE_B_URL" ]] || fail 'Expected two different decode origins.'
[[ ${AIPERF_UNSAFE_OVERRIDE:-false} == false && ${AIPERF_EXPERIMENTAL_FAST:-0} == 0 ]] ||
    fail 'This client requires the standard replay.'
[[ -z ${MAX_MODEL_LEN:-} && -z ${AIPERF_EXTRA_INPUTS:-} ]] || fail 'Use the unfiltered corpus and default request body.'

cd "$CLIENT_DIR"
export HF_HOME="$CLIENT_DIR/cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_HUB_CACHE="$HF_HOME/hub" HF_DATASETS_CACHE="$HF_HOME/datasets"
export MODEL=meta-models/Muse-Spark-Open-816B-A42B-NVFP4
export SERVED_MODEL_NAME="$MODEL" FRAMEWORK=sglang PRECISION=fp4 SPEC_DECODING=dflash
export IS_MULTINODE=true DISAGG=true PREFILL_NUM_WORKERS=1 DECODE_NUM_WORKERS=2
export DECODE_TP=8 DECODE_EP=1 DECODE_PP_SIZE=1 TP=8 EP_SIZE=1
export PREFILL_PCP_SIZE=1 DECODE_PCP_SIZE=1 PREFILL_DCP_SIZE=1 DECODE_DCP_SIZE=1
export KV_OFFLOADING=dram KV_OFFLOAD_BACKEND=hicache KV_OFFLOAD_BACKEND_METADATA='{"name":"hicache"}'
export AIPERF_HTTP_IP_VERSION=auto AIPERF_SERVER_URL="$ROUTER_URL"
export AIPERF_SERVER_METRICS_URLS="$PREFILL_URL/metrics,$DECODE_A_URL/metrics,$DECODE_B_URL/metrics"
export AIPERF_REQUIRED_SERVER_METRIC_PREFIX=sglang:
export DURATION=3600 AGENTIC_WARMUP_GRACE_PERIOD=3600
export AIPERF_WARMUP_REQUESTS_PER_LANE="${AIPERF_WARMUP_REQUESTS_PER_LANE:-10}"
[[ $AIPERF_WARMUP_REQUESTS_PER_LANE =~ ^[1-9][0-9]*$ ]] || fail 'Expected a positive warmup count.'
export AIPERF_FAILED_REQUEST_THRESHOLD=0.10 AIPERF_LIVE_FAILED_REQUEST_THRESHOLD=0.10
export AIPERF_TRACE_IDLE_GAP_CAP_SECONDS=300 AIPERF_DATASET_WEKA_LIVE_ASSISTANT_RESPONSES=0
export AGENTIC_OUTPUT_DIR="$CLIENT_DIR/results" RESULT_FILENAME="muse_1p2d_${1}_c${CONC}"
export RESULT_DIR="$AGENTIC_OUTPUT_DIR/$RESULT_FILENAME"
# The published snapshot has already been staged and checked by prepare.sh.
source "$INFMAX_CONTAINER_WORKSPACE/benchmarks/benchmark_lib.sh"
TRACE_SOURCE_FLAG='--public-dataset semianalysis_cc_traces_weka_062126'
build_replay_cmd "$RESULT_DIR"
[[ " $REPLAY_CMD " == *" --server-metrics $PREFILL_URL/metrics $DECODE_A_URL/metrics $DECODE_B_URL/metrics "* ]] ||
    fail 'Use an InferenceX build with multi-endpoint server metrics.'
if [[ ${2:-} == --print-command ]]; then
    printf '%s\n' "$REPLAY_CMD"
    exit 0
fi
[[ -x "$AIPERF_VENV/bin/aiperf" && -x "$AIPERF_VENV/bin/python" ]] || fail 'Missing preinstalled AIPerf environment.'
mkdir -p "$AGENTIC_OUTPUT_DIR"
mkdir "$RESULT_DIR"
run_agentic_replay_and_write_outputs "$RESULT_DIR"
# The native prefix check accepts a single reporting engine. Require all three
# workers in the exported profiling series for this disaggregated layout.
"$AIPERF_PYTHON" - "$RESULT_DIR/aiperf_artifacts/server_metrics_export.json" <<'PY'
import json
import os
import sys

with open(sys.argv[1], encoding="utf-8") as stream:
    export = json.load(stream)
if export.get("metrics_phase") != "profiling":
    raise SystemExit("Expected profiling server metrics")
series = {
    row.get("endpoint_url")
    for name, metric in export["metrics"].items()
    if name.startswith("sglang:")
    for row in metric["series"]
}
for role in ("PREFILL_URL", "DECODE_A_URL", "DECODE_B_URL"):
    if os.environ[role] + "/metrics" not in series:
        raise SystemExit(f"Missing profiling metrics for {role}")
PY
