#!/usr/bin/env bash
# Settings of scripts/serve-auto.sh for each size of card, without a card: the peak on the card, from the runs of 28/12, stays under what is free.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"; dir="$(mktemp -d)"; trap 'rm -r "$dir"' EXIT
truncate -s 34760000000 "$dir/s.gguf"; truncate -s 28850000000 "$dir/xxs.gguf"
bad=0
# file, free MiB, context ("" = default) -> prints the settings and checks pool + what goes beside it
one() {
  local out pool most beside shadow
  out=$(env -u DS4_M5_POOL_MIB PRINT=1 VRAM_FREE_MIB="$2" bash "$here/scripts/serve-auto.sh" "$dir/$1.gguf" 8080 ${3:-} 2>&1 | tail -n 1) || true
  pool=$(sed -n 's/^pool=\([0-9]*\) .*/\1/p' <<<"$out")
  echo "$1 $2 ${3:-}: $out"
  [ -n "$pool" ] || { [ "${4:-}" = no ] || bad=1; return 0; }
  [ "${4:-}" != no ] || bad=1
  most=$(sed -n 's/.* most=\([0-9]*\) .*/\1/p' <<<"$out"); [ "$most" -ge "$pool" ] || bad=1
  if [ "$2" -ge 29500 ]; then
    if [ "$1" = s ]; then beside=5737; else beside=5527; fi
    beside=$(( beside + (${3:-262144} - 262144)*13/2048 ))
    [ $(( pool + beside + 700 )) -le "$2" ] || { echo "  too much: $pool + $beside"; bad=1; }
    grep -q 'mtp=512 .* lend=0 milestones=8' <<<"$out" || bad=1
  fi
}
for f in s xxs; do for free in 29500 30000 30700 31500 32108 32600; do one $f $free; done; one $f 32108 131072; one $f 24122; one $f 23000; one $f 15825; one $f 14900; one $f 11865; done
one xxs 7828; one xxs 7828 65536; one xxs 7168; one xxs 6700; one xxs 6000 "" no; one s 7828 "" no
# every expert on the card from 30700 MiB on, never with the larger weights
[ "$(PRINT=1 VRAM_FREE_MIB=30800 bash "$here/scripts/serve-auto.sh" "$dir/xxs.gguf" | sed -n 's/^pool=\([0-9]*\) .*/\1/p')" -ge 24396 ] || bad=1
[ "$bad" = 0 ] && echo "serve-auto settings: PASS" || { echo "serve-auto settings: FAIL"; exit 1; }
