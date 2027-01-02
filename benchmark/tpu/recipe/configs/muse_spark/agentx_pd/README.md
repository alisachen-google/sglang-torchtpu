# Offline AgentX client for Muse Spark 1P2D

This client runs one arm with a local MiniLB, one prefill worker and two
decode workers. It uses the InferenceX command builder, replay, aggregation
and validation functions. It leaves the serving processes alone. Use a
fresh client container or shell for each arm.

## Stage the inputs

Use the same InferenceX build and tokenizer files for both arms. The build
needs a preinstalled AIPerf environment and support for multiple metrics
URLs in `benchmarks/benchmark_lib.sh`. The client needs at least several
GiB of free scratch space for the local snapshot, Arrow cache and results.

```bash
export CLIENT_DIR=/tmp/muse-client-pp8
export TOKENIZER_DIR=/mnt/checkpoints/muse-spark
export TRACES_FILE=/mnt/datasets/cc-traces-weka-062126/traces.jsonl
bash prepare.sh
```

Use an authorized copy of the tokenizer from the served checkpoint.
The preparation step copies six data files and uses a local fingerprint
as the Hugging Face cache key. It checks the SHA-256 of the unmodified
[public trace file](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126/blob/main/traces.jsonl)
from revision `23f152f`. The public loader sees the verified file in the
matching dataset directory under the client working directory. Do not
reuse a partially staged directory.

## Check and run

After all workers and the gateway are healthy, set the HTTP origins.
Use the worker addresses reachable from the client. Include brackets
around IPv6 addresses.

```bash
export INFMAX_CONTAINER_WORKSPACE=/opt/InferenceX
export AIPERF_VENV=/opt/aiperf-venv
export ROUTER_URL=http://127.0.0.1:30000
export PREFILL_URL=http://prefill:30001
export DECODE_A_URL=http://decode-a:30002
export DECODE_B_URL=http://decode-b:30002
export CONC=66
bash run.sh pp8 --print-command
bash run.sh pp8
```

For SP+EP use `spep` in both commands with that group's four origins.
Start both clients together after preparing the data. The launcher uses
a one-hour profile, a 3,600-second warmup grace period and ten warmup
requests per lane. For an experiment with a different warmup count, set
`AIPERF_WARMUP_REQUESTS_PER_LANE` explicitly and identically on both sides.
Record that choice with the server options and the immutable image IDs.

The top-level profiling export must contain an SGLang series from every
worker. Missing series fail the command. Inspect the raw result files
under `$CLIENT_DIR/results` for metric coverage, errors and cancellations.
The aggregate describes 24 logical devices per group, eight for prefill
and sixteen for decode. On TPU7x that corresponds to 12 physical chips.
Use total throughput divided by the measured physical chip count for
per-chip comparisons.

These scripts check the client path. They do not certify submission
eligibility, verify the server's speculative acceptance settings or
replace a separate real-output evaluation.
