#!/usr/bin/env bash
# Muse Glimmer 1.5 30B - start the OpenAI-compatible server: draft model, images, 1M context, guaranteed JSON.
# Usage: scripts/serve-glimmer.sh            the original model, served as "muse-glimmer"
#        scripts/serve-glimmer-uncensored.sh the CHiPS model, served as "muse-glimmer-uncensored"
#        scripts/serve-glimmer-16gb.sh, scripts/serve-glimmer-uncensored-16gb.sh   the same two for a card of 16 GB
#        scripts/serve-glimmer-12gb.sh      smaller weights, for a card of 12 GB
#   MODELS=models   directory of the GGUF files
#   PORT=8000 HOST=127.0.0.1
#   CTX=1048576     context in tokens; 131072 takes 3.6 GiB less GPU memory
#                   CTX=auto takes the largest of 1048576, 524288, .. 32768 that fits in the GPU memory free at that moment, and
#                   says which.  Draft and images are kept; when 32768 does not fit, the server says what is missing and stops.
#   VRAM_MARGIN_MB=256   what CTX=auto leaves free; 256 is a supposed value, a desktop or a game may want more
#   MODEL, NAME     another language file, another name
#   DRAFT, VISION   other files for the draft model and the image encoder
#   KEEP=~/.cache/ds4   folder where long conversations are kept, so that their documents are not read twice:
#                   private files, 50 GB of the disk always left free.  KEEP=off keeps nothing.
#   KEEP_MB=32768   most space they take, the oldest go first
# Other arguments go to ds4-server, e.g. --cors.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
dir="${MODELS:-$here/models}"
model="${MODEL:-$dir/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf}"
draft="${DRAFT:-$dir/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf}"
vision="${VISION:-$dir/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf}"
[ -x "$here/ds4-server" ] || { echo "ds4-server not found: run 'make cuda-rtx' first" >&2; exit 1; }
for f in "$model" "$draft" "$vision"; do
  [ -f "$f" ] || { echo "file not found: $f (set MODELS to the directory of the GGUF files)" >&2; exit 1; }
done
[ -n "${GLIMMER_ROCM:-}" ] || export LD_LIBRARY_PATH="${CUDA_HOME:-/usr/local/cuda}/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"      # serve-glimmer-radeon.sh has set the one of ROCm
keep=()
if [ "${KEEP:-}" != off ]; then keep=(--kv-disk-dir "${KEEP:-$HOME/.cache/ds4}" --kv-disk-space-mb "${KEEP_MB:-32768}"); fi
margin=()
if [ -n "${VRAM_MARGIN_MB:-}" ]; then margin=(--vram-margin-mb "$VRAM_MARGIN_MB"); fi
exec "$here/ds4-server" -m "$model" --mtp-model "$draft" --vision "$vision" --model-name "${NAME:-muse-glimmer}" \
  --host "${HOST:-127.0.0.1}" --port "${PORT:-8000}" -c "${CTX:-1048576}" "${margin[@]}" "${keep[@]}" "$@"
