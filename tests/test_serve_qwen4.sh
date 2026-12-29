#!/usr/bin/env bash
# scripts/serve-qwen4-auto.sh in a control group shared with other programs: what it finds left, without a card (BIN prints its arguments).
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"; dir="$(mktemp -d)"; trap 'rm -r "$dir"' EXIT; bad=0
mkdir -p "$dir/top/box/app"; touch "$dir/m.gguf"; echo max > "$dir/top/box/app/memory.max"; echo 5 > "$dir/top/box/app/memory.current"
# limit, what others hold, file pages (GiB); free MiB of the card; what the script must say
one() {
  echo $(( $1 << 30 )) > "$dir/top/box/memory.max"; echo $(( ($2 + $3) << 30 )) > "$dir/top/box/memory.current"; printf 'anon 1\nactive_file %d\ninactive_file 0\nfile 99\n' $(( $3 << 30 )) > "$dir/top/box/memory.stat"
  local out; out=$(CGROUP_TOP="$dir/top" CGROUP_AT=/box/app VRAM_FREE_MIB="$4" DRAFT=off BIN=/bin/echo bash "$here/scripts/serve-qwen4-auto.sh" "$dir/m.gguf" 2>&1 | head -n 1) || true
  if [[ "$out" == *"$5"* ]]; then echo "ok   $out"; else echo "FAIL $out (expected: $5)"; bad=1; fi
}
have=$(awk '/^MemAvailable:/{print int($2/1024)}' /proc/meminfo)
if [ "$have" -ge 24600 ]; then
  one 24 0 0 7168 "24576 MiB of RAM, context 16384, prompts by 2048 (lent places: 1), n-grams: ram"
  one 24 0 9 7168 "24576 MiB of RAM"                       # file pages are not taken
  one 24 3 0 7168 "21504 MiB of RAM, context 16384, prompts by 1024 (lent places: 1), n-grams: disk"
else echo "less than 24 GiB free here: three cases left out"; fi
one 11 0 0 7168 "11264 MiB of RAM, context 16384, prompts by 1024 (lent places: 1), n-grams: disk"
one 11 3 0 7168 "8192 MiB of RAM left: 10488 needed with 7168 MiB of card"
[ "$bad" = 0 ] && echo "serve-qwen4 in a shared group: PASS" || { echo "serve-qwen4 in a shared group: FAIL"; exit 1; }
