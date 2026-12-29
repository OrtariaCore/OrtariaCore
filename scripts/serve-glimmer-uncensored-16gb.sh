#!/usr/bin/env bash
# Muse Glimmer 1.5 30B, uncensored, on a card of 16 GB.  Same settings and variables as serve-glimmer-16gb.sh.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
export MODEL="${MODEL:-${MODELS:-$here/models}/Muse-Glimmer-1.5-30B-Uncensored-Ortaria-16GB.gguf}"
export NAME="${NAME:-muse-glimmer-uncensored}"
exec "$here/scripts/serve-glimmer-16gb.sh" "$@"
