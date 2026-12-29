#!/usr/bin/env bash
# Muse Glimmer 1.5 30B on a card of 12 GB: the 2.5-bit file of Ora Computing, 65536 tokens of context, draft model, images,
# guaranteed JSON.  Language model and draft stay on the card, which nothing else, not even a desktop, should use.  The
# token embeddings and the image encoder are locked in RAM.
# It takes up to 10,983 MiB of GPU memory in all, and 2.5 GB of RAM.
#   CTX=65536       context in tokens; 128000 takes 248 MiB more.  A context too large for the card is refused, with what it
#                   needs and what is free.  CTX=auto leaves 256 MiB free, so it may take 32768: see serve-glimmer.sh.
#   VISION          another image encoder
# The other settings and variables are those of serve-glimmer.sh.  The language file is not the one of the 24 or 16 GB
# versions, the draft model and the image encoder are.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
export MODEL="${MODEL:-${MODELS:-$here/models}/Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf}"
export CTX="${CTX:-65536}"
exec "$here/scripts/serve-glimmer.sh" "$@"
