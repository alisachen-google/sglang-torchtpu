#!/usr/bin/env bash
# Run the reviewed commands inside the pinned image, once per process.
set -euo pipefail

fail() { printf '%s\n' "$*" >&2; exit 2; }
schedule=fcfs
admission=()
if [[ ${1:-} == --tuned ]]; then
    shift
    schedule=lpf
    admission=(--mini-lb-wait-for-prefill --queue-size 100 --queue-timeout-secs 1200)
fi
spep=false
if [[ ${1:-} == --spep-control ]]; then
    shift
    spep=true
fi
# Keep loader selection local to this worker command.
checkpoint_io=mmap
if [[ ${1:-} == --checkpoint-io ]]; then
    case "${2:-}" in
        mmap|mmap-only|buffered) checkpoint_io=$2 ;;
        *) fail 'Choose mmap, mmap-only or buffered for --checkpoint-io.' ;;
    esac
    shift 2
    [[ ${2:-} != router ]] || fail 'Checkpoint I/O applies to workers only.'
fi
case "$*" in
    "serve prefill"|"serve decode"|"agentx prefill"|"agentx decode"|"serve router") ;;
    *) fail 'Usage: run.sh [--tuned] [--spep-control] [--checkpoint-io mmap|mmap-only|buffered] {serve {prefill|decode|router}|agentx {prefill|decode}}' ;;
esac
[[ $# == 2 ]] || fail 'Specify the mode and role separately.'
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

# Check inherited overrides before starting either a client-facing or TPU role.
for key in SGLANG_PP_LAYER_PARTITION SGLANG_RAIDEN_PIPELINE_TRANSFER \
    SGLANG_TPU_DRAM_OFFLOAD_PEER_PP_SIZE SGLANG_TPU_MUSE_MOE_MODE \
    SGLANG_TPU_MUSE_PP_PREFILL SGLANG_TPU_MUSE_MK_PREFILL \
    SGLANG_TPU_MUSE_MK_PREFILL_SP SGLANG_TPU_MUSE_MK_SP_EP_LAYOUT \
    SGLANG_TORCHTPU_SRC SGLANG_TPU_SPEC_SIMULATE_ACC_LEN_BY_STEPS \
    SGLANG_TPU_DFLASH_ADAPTIVE_VERIFY "${!SGLANG_SIMULATE_ACC_@}"; do
    [[ -z ${!key:-} ]] || fail "Remove inherited $key before launch."
done
for key in SGLANG_NVFP4_CKPT_FP8_NEXTN_MOE SGLANG_TPU_DFLASH_FP8_DRAFT \
    SGLANG_TPU_DFLASH2_MEGAKERNEL SGLANG_MINI_LB_DISABLE_GUARDRAILS \
    SGLANG_MINI_LB_DECODE_PREFER_READY_GAP SGLANG_MINI_LB_DECODE_PREALLOC_BACKLOG; do
    case "${!key:-0}" in
        0|false|False|FALSE) ;;
        *) fail "Unexpected override of $key." ;;
    esac
done

if [[ $2 == router ]]; then
    for key in "${!SGLANG_MINI_LB_@}"; do
        [[ -z ${!key:-} ]] || fail "Remove inherited $key so the recipe owns router settings."
    done
    : "${PREFILL_URL:?Missing prefill origin}"
    : "${DECODE_A_URL:?Missing first decode origin}"
    : "${DECODE_B_URL:?Missing second decode origin}"
    for url in "$PREFILL_URL" "$DECODE_A_URL" "$DECODE_B_URL"; do
        [[ $url =~ ^http://[^/@[:space:]?#]+:[0-9]+$ ]] || fail 'Use HTTP origins with an explicit port.'
    done
    [[ $PREFILL_URL == *:30001 && $DECODE_A_URL == *:30002 && $DECODE_B_URL == *:30002 ]] ||
        fail 'Use the ports of the worker commands.'
    [[ $DECODE_A_URL != "$DECODE_B_URL" ]] || fail 'The two decode workers must be distinct.'
    source "$root/router.sh"
    exit
fi

if [[ $1 == agentx ]]; then
    # Only the Muse DFlash2 thinking-on, standard-verify, width-8 recipe.
    # The width includes the bonus token. The golden curve uses key 7.
    export SGLANG_SIMULATE_ACC_LEN=4.05
    export SGLANG_SIMULATE_ACC_METHOD=match-expected
    export SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token
fi
source "$root/common.sh"
source "$root/$2.sh"
