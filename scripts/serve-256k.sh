#!/usr/bin/env bash
# NemoChonk-3090 — start the OpenAI-compatible server (256K-capable profile).
# Usage: scripts/serve-256k.sh <model.gguf> [port] [ctx]
#   SLOTS=6150   if the GPU also drives a display (default 6300)
#   MEMCAP=24G   RAM cap for the server process (cgroup, needs systemd --user); MEMCAP=off to disable
#   KV_DIR=dir   keep the state of long prompts there (KV_MB, default 8192; 6.5 MB for 1000 tokens), so that they are not read again after a restart.
#                Each state has the fingerprint of its weights: several models can share the folder, none reads those of another
#   VISION=file  image encoder; default: mistral5-nano-vision-q8_0.gguf beside the model, when it is there; VISION=off: no images.
#                It stays in its file: nothing of it is on the card, and text is as without it, until an image comes.  The image is read
#                between two answers, in memory of the card that is free or borrowed for that time, smaller when there is too little
#   REQUEST_MB=320   RAM for the requests above 64 KiB, counted in MEMCAP: 16 MiB each at most (N/20), 413 or 503 beyond
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
model="${1:?usage: $0 <model.gguf> [port] [ctx]}"
port="${2:-8080}"
ctx="${3:-262144}"
slots="${SLOTS:-6300}"
memcap="${MEMCAP:-24G}"
bin="${BIN:-$here/ds4-server}"
engine="${CARD_ENGINE:-}"      # --cuda, or --rocm for a Radeon; given by serve-auto.sh, else looked for here
[ -n "$engine" ] || { . "$here/scripts/card.sh"; if card_find 2>/dev/null; then engine=$card_engine; else engine=--cuda; fi; }
[ -x "$bin" ] || { echo "ds4-server not found: run 'make -j8 cuda CUDA_ARCH=sm_86' first (Radeon: 'make -j8 radeon ROCM_ARCH=gfx1100', with the name of the card: docs/RADEON.md)" >&2; exit 1; }
[ -f "$model" ] || { echo "model not found: $model" >&2; exit 1; }
vision="${VISION:-$(dirname "$model")/mistral5-nano-vision-q8_0.gguf}"
if [ "$vision" = off ] || { [ -z "${VISION:-}" ] && [ ! -f "$vision" ]; }; then vision=
elif [ ! -f "$vision" ]; then echo "image encoder not found: $vision (VISION=off: without images)" >&2; exit 1; fi

if [ "$engine" = --rocm ]; then
  export LD_LIBRARY_PATH="${ROCM_PATH:-/opt/rocm}/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  export GPU_MAX_HW_QUEUES="${GPU_MAX_HW_QUEUES:-8}"       # four by default: the copies and the two streams of launches each need their own
else export LD_LIBRARY_PATH="${CUDA_HOME:-/usr/local/cuda}/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"; fi
export DS4_CUDA_NO_Q8_F16_CACHE=1
export DS4_CUDA_END_STREAM_SYNC=1
export DS4_CUDA_MODEL_COPY_CHUNK_MB=16
export DS4_M5_RAM_TIER=1
export DS4_M5_HOTLIST="$here/assets/hotlist.txt"
export DS4_M5_SHADOW_SLOTS=0
export DS4_M5_SEG_GRAPH=1
# 2048 needs SLOTS<=6300 at 256K: 6500 ran out of VRAM on a 128K-token prompt
export DS4_M5_PREFILL_CHUNK="${PREFILL_CHUNK:-2048}"
export DS4_M5_LONG_CHUNK="${PREFILL_CHUNK:-2048}"
export DS4_M5_GPU_SAMPLE="${GPU_SAMPLE:-1}"   # 0 = previous sampling path, same tokens
export DS4_M5_ADAPT_TOTAL=1200
# Kernels wait on the card for copies of other streams: no two streams may share a hardware queue.
export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-32}"
export DS4_M5_MTP_DRAFT_VOCAB="${DS4_M5_MTP_DRAFT_VOCAB:-98304}"
unset DS4_M5_GDP_WY_TF32   # faster but hurts long-context recall: keep off

cmd=("$bin" "$engine" -m "$model" -c "$ctx"
     --ssd-streaming --ssd-streaming-cache-experts "$slots"
     --mtp --mtp-draft 2 --host 127.0.0.1 --port "$port" --request-memory-mb "${REQUEST_MB:-320}")
[ -z "$vision" ] || cmd+=(--vision "$vision")
[ -z "${KV_DIR:-}" ] || cmd+=(--kv-disk-dir "$KV_DIR" --kv-disk-space-mb "${KV_MB:-8192}" --kv-cache-continued-interval-tokens 32768)

echo "NemoChonk-3090: ctx=$ctx slots=$slots port=$port memcap=$memcap images=${vision:-no} (load takes ~1 min)"
if [ "$memcap" != off ] && command -v systemd-run >/dev/null && systemctl --user show-environment >/dev/null 2>&1; then
  exec systemd-run --user --scope --quiet -p MemoryMax="$memcap" -p MemorySwapMax=0 "${cmd[@]}"
else
  exec "${cmd[@]}"
fi
