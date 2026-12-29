#!/usr/bin/env bash
# Muse Glimmer 1.5 30B, uncensored (CHiPS abliterated).  Same settings and variables as serve-glimmer.sh.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
export MODEL="${MODEL:-${MODELS:-$here/models}/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-UD-Q4_K_XL.gguf}"
export NAME="${NAME:-muse-glimmer-uncensored}"
exec "$here/scripts/serve-glimmer.sh" "$@"
