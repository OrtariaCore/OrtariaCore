#!/usr/bin/env bash
# Muse Glimmer 1.5 30B on a card of 16 GB: 3-bit weights, 262144 tokens of context, draft model, images, guaranteed JSON.
# It takes up to 15,302 MiB of GPU memory in all: nothing else, not even a desktop, should use the card.  And 5 GB of RAM,
# most of it locked: the embeddings and the image encoder.
#   CTX=262144      context in tokens; 131072 takes 0.5 GiB less GPU memory, for a card that is a little short of it.
#                   A context too large for the card is refused.  CTX=auto takes the largest that fits: see serve-glimmer.sh.
# The other settings and variables are those of serve-glimmer.sh.  The language file is not the one of the 24 GB version,
# the draft model and the image encoder are.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
export MODEL="${MODEL:-${MODELS:-$here/models}/Muse-Glimmer-1.5-30B-Ortaria-16GB.gguf}"
export CTX="${CTX:-262144}"
exec "$here/scripts/serve-glimmer.sh" "$@"
