#!/usr/bin/env bash
# Stage data only. Keep the published loader and the served model ID intact.
set -euo pipefail
umask 077

: "${CLIENT_DIR:?Set CLIENT_DIR to a new absolute directory on local storage}"
: "${TOKENIZER_DIR:?Set TOKENIZER_DIR to the mounted Muse Spark checkpoint}"
: "${TRACES_FILE:?Set TRACES_FILE to the unmodified 062126 traces.jsonl}"
[[ $CLIENT_DIR == /* && $CLIENT_DIR != *[[:space:]]* ]] || exit 2
mkdir -- "$CLIENT_DIR"

traces="$CLIENT_DIR/semianalysisai/cc-traces-weka-062126"
model="$CLIENT_DIR/cache/hub/models--meta-models--Muse-Spark-Open-816B-A42B-NVFP4"
mkdir -p "$traces" "$model"/{refs,snapshots,staging}
# Materialize only tokenizer data. Do not copy custom Python code or weights.
for name in config.json tokenizer.json tokenizer_config.json special_tokens_map.json \
            generation_config.json chat_template.jinja; do
    [[ -s "$TOKENIZER_DIR/$name" ]] || { echo "Missing $name" >&2; exit 2; }
    cp -- "$TOKENIZER_DIR/$name" "$model/staging/$name"
done
(
    cd "$model/staging"
    sha256sum -- * > "$CLIENT_DIR/tokenizer.sha256"
)
read -r fingerprint _ < <(sha256sum "$CLIENT_DIR/tokenizer.sha256")
mv "$model/staging" "$model/snapshots/local-$fingerprint"
printf 'local-%s' "$fingerprint" > "$model/refs/main"

cp -- "$TRACES_FILE" "$traces/traces.jsonl"
(
    cd "$traces"
    # Public SHA-256 at semianalysisai/cc-traces-weka-062126, revision 23f152f.
    echo '29b6a19e751ff5230771519aab755f80a0f43a4ba9cf96b72d3a6a437ec99276  traces.jsonl' | sha256sum -c -
)
touch "$CLIENT_DIR/prepared"
