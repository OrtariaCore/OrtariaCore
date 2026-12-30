#!/usr/bin/env bash
# NemoChonk, packed weights (gguf-tools/merge_gsq): settings chosen from the free memory of the card.
# Usage: scripts/serve-auto.sh <model.gguf | folder with both> [port] [ctx]
#   a folder: the IQ2_S weights from 16 GB of card on, the IQ2_XXS ones below
#   VRAM_FREE_MIB=n  use this instead of asking the card
#   DS4_M5_CPU_EXPERTS=8  8 GB behind half the bus of PCIe 4.0 x16: +21 % measured, but other rounding, so other texts
#   VISION=file|off  image encoder, see serve-256k.sh; default: mistral5-nano-vision-q8_0.gguf beside the model, when it is there.  The settings
#                    below do not change with it.  Largest image, by what the card can lend for that time: see docs/NEMOCHONK.md
#   PRINT=1          only says which settings it would take
#   ALL_OPTIONS=0    24 GB: without the options of the smaller cards (on by default, chosen by the owner: +3 % measured, same texts)
#   Radeon (RX 6600 to 9070): found when there is no GeForce, see scripts/card.sh; same settings for the same memory, not measured yet.
#                    Two sizes GeForce cards do not have here, 10 and 20 GB; and with a narrow bus (RX 6600 and 7600: 8 lanes; or an old
#                    slot) DS4_M5_CPU_EXPERTS is on by itself, from 4 cores with AVX2 on: DS4_M5_CPU_EXPERTS=0 puts it off
# Every setting can be given in the environment and is then left alone.
# The profiles were measured on a 3090 with the rest of its memory taken away, not on real smaller cards.  The one of 32 GB is computed
# from a run of the 24 GB one on a 5090, and not measured.
# RAM: the server counts what it needs before it takes any.  With too little it gives up the second copies, then the states of the prompts,
# then takes the rest of the card (DS4_M5_POOL_MAX_MIB), then reads the embeddings from the file; if that is not enough, it says so and stops.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
model="${1:?usage: $0 <model.gguf> [port] [ctx]}"
port="${2:-8080}"
. "$here/scripts/card.sh"
card_find; free=$card_free
export CARD_ENGINE="$card_engine"
if [ -d "$model" ]; then
  if [ "$free" -ge 14000 ]; then kind=IQ2_S; else kind=IQ2_XXS; fi
  # both ways of writing the kind, IQ2_S and iq2s; the packed files (*m5r2*) before the others, and never a guess between two
  found=(); packed=()
  shopt -s nullglob nocasematch
  for f in "$model"/*.gguf; do
    [[ "${f##*/}" =~ (^|[^a-z0-9])(${kind}|${kind/_/})([^a-z0-9]|$) ]] || continue
    found+=("$f"); [[ "${f##*/}" != *m5r2* ]] || packed+=("$f")
  done
  shopt -u nullglob nocasematch
  [ "${#packed[@]}" = 0 ] || found=("${packed[@]}")
  [ "${#found[@]}" -gt 0 ] || { echo "no *$kind*.gguf in $model: the weights for a card with $free MiB free" >&2; exit 1; }
  [ "${#found[@]}" = 1 ] || { echo "several $kind weights in $model, give the one to use:" >&2; printf '  %s\n' "${found[@]}" >&2; exit 1; }
  model="${found[0]}"
fi
gib=$(( $(stat -Lc %s "$model") / 1073741824 ))   # IQ2_S: 32, IQ2_XXS: 26

# free memory the profile was made for, experts kept on the card, slots of the draft, prompt chunk, context,
# second copies in RAM (GiB): smaller weights leave more room for them under the same 24 GiB
# requests: RAM kept for the large ones (MiB), under the same limit: what several at once can take at most
# 32 GB: what the server takes beside the experts at 256K, 5737 MiB with IQ2_S and 5527 with IQ2_XXS (5090, 28/12: peak of 23587 MiB with
# 17850 of experts, 32108 free), and 763 left free.  IQ2_XXS: every expert from 30700 MiB free on; IQ2_S (29844 MiB of them) never.
big=0
if   [ "$free" -ge 29500 ]; then
  big=1 want=$free mtp=512 chunk=2048 ctx=262144 small=2 large=8 requests=1024
  if [ "$gib" -ge 29 ]; then pool=$(( free - 6500 )); else pool=$(( free - 6290 )); [ "$pool" -le 24500 ] || pool=24500; fi
elif [ "$free" -ge 21500 ]; then want=23550 pool=17500 mtp=320 chunk=2048 ctx=262144 small=8   large=8   requests=1024
elif [ "$free" -ge 19300 ] && [ "$card_kind" = amd ]; then      # 20 GB, a size GeForce cards do not have: the settings of 16 GB, the rest for experts
  want=19300 pool=13700 mtp=96 chunk=2048 ctx=262144 small=8 large=5 requests=512
elif [ "$free" -ge 14000 ]; then want=14900 pool=9300  mtp=96  chunk=2048 ctx=262144 small=6.8 large=1   requests=512
elif [ "$free" -ge 10500 ]; then want=11264 pool=6600  mtp=40  chunk=1024 ctx=131072 small=4.2 large=0   requests=256
elif [ "$free" -ge 8700 ] && [ "$card_kind" = amd ]; then       # 10 GB (RX 6700): what goes beside the experts is the same with 8 and 12 GB
  want=9216 pool=4548 mtp=40 chunk=1024 ctx=131072 small=2.5 large=0 requests=256
elif [ "$free" -ge 6700 ];  then want=7168  pool=2500  mtp=40  chunk=1024 ctx=131072 small=0.7 large=0   requests=256
else echo "$free MiB free on the card: 6700 needed" >&2; exit 1; fi
if [ "$gib" -ge 29 ] && [ "$free" -lt 10500 ]; then
  echo "These weights need about 28 GiB of RAM with this card: take the smaller ones (IQ2_XXS), or set MEMCAP." >&2
  [ -n "${MEMCAP:-}" ] || exit 1
fi
# IQ2_S with 12 GB: half the context, for enough experts on the card to stay under 24 GiB of RAM
# and for 128 MiB of requests (5 MB each at most)
[ "$gib" -lt 29 ] || [ "$pool" != 6600 ] || { pool=7030; ctx=45056; requests=128; }
options=1
if [ "$free" -ge 21500 ] && [ "$big" = 0 ]; then
  options="${ALL_OPTIONS:-1}"
  [ "$options" != 1 ] || pool=17850
fi
# less memory than the profile expects, or another context (6.5 MiB for 1024 tokens): fewer experts on the card, more in RAM
asked="${3:-$ctx}"
less=$(( (free < want ? want - free : 0) + (asked - ctx) * 13 / 2048 )); pool=$(( pool - less )); ctx=$asked
# what the card has beyond the profile, for more experts when the RAM is short; 60 MiB stay free
most=$(( free > want + 60 ? pool + free - want - 60 : pool ))
[ "$pool" -ge 1500 ] || { echo "Context too large for this card" >&2; exit 1; }

[ -n "${DS4_M5_POOL_MIB:-}" ] || export DS4_M5_POOL_MAX_MIB="${DS4_M5_POOL_MAX_MIB:-$most}"
export DS4_M5_POOL_MIB="${DS4_M5_POOL_MIB:-$pool}" DS4_M5_MTP_SEED="${DS4_M5_MTP_SEED:-$mtp}" PREFILL_CHUNK="${PREFILL_CHUNK:-$chunk}"
if [ "$gib" -ge 29 ]; then shadow=$large; else shadow=$small; fi
shadow="$(LC_ALL=C awk -v s="$shadow" -v l="$less" 'BEGIN { s -= l/1024; printf "%.2f", (s > 0 ? s : 0) }')"     # they are in RAM then
export DS4_M5_SHADOW_GIB="${DS4_M5_SHADOW_GIB:-$shadow}"
if [ "$options" = 1 ]; then
  # experts kept by their value; prompt buffers and unused context lent to them; draft as deep as it is sure, among fewer words
  # nothing lent where the first word came more than 0.1 s later: 24 GB (3 s at 225K, for no more speed), and 16 GB with
  # IQ2_XXS (0.1 s at 32K, 2.5 s at 225K, for +6 %)
  lend=1; if [ "$free" -ge 21500 ] || { [ "$free" -ge 14000 ] && [ "$gib" -lt 29 ]; }; then lend=0; fi
  export DS4_M5_LEND="${DS4_M5_LEND:-$lend}" DS4_M5_LEND_KV="${DS4_M5_LEND_KV:-$lend}" DS4_M5_CACHE_SCORE="${DS4_M5_CACHE_SCORE:-1}"
  export DS4_M5_MTP_DRAFT_VOCAB="${DS4_M5_MTP_DRAFT_VOCAB:-49152}"
  export DS4_M5_T1_DEPTH="${DS4_M5_T1_DEPTH:-conf}" DS4_M5_DRAFT_DRAW="${DS4_M5_DRAFT_DRAW:-1}" DS4_M5_MTP_MISS="${DS4_M5_MTP_MISS:-3}"
  if [ "$free" -ge 21500 ]; then
    export DS4_M5_PROMOTE_HITS="${DS4_M5_PROMOTE_HITS:-1}" DS4_M5_EARLY_START="${DS4_M5_EARLY_START:-1}" DS4_M5_CONF_MIN="${DS4_M5_CONF_MIN:-0.33,0.28,0.50}"
  elif [ "$free" -lt 10500 ]; then
    export DS4_M5_CONF_MIN="${DS4_M5_CONF_MIN:-0.55,0.55,0.75}"
  fi
fi
# states of the prompt kept in RAM (27 MiB each): another question on the same document starts from the last one.  The
# smaller cards have no RAM left for them under 24 GiB.
if [ "$free" -ge 21500 ]; then export DS4_M5_MILESTONES="${DS4_M5_MILESTONES:-8}"; fi
export REQUEST_MB="${REQUEST_MB:-$requests}"
# Radeon behind less than 20 GB/s (PCIe 4.0 with 16 lanes: 32): half of the experts a layer misses are computed where they are, in RAM.
# Measured on a GeForce with 8 GB behind half its bus only; supposed for the others.
bus=
if [ "$card_kind" = amd ] && [ -n "$card_bus" ]; then
  bus=", bus of $(( card_bus / 1000 )) GB/s"
  cores=$(nproc 2>/dev/null || echo 1)
  if [ "$card_bus" -lt 20000 ] && [ "$cores" -ge 4 ] && [ "$big" = 0 ] && [ -z "${DS4_M5_CPU_EXPERTS+x}" ] && grep -qw avx2 "${CPUINFO:-/proc/cpuinfo}"; then
    export DS4_M5_CPU_EXPERTS=$(( cores < 8 ? cores : 8 ))
  fi
  [ "${DS4_M5_CPU_EXPERTS:-0}" = 0 ] || bus="$bus: part of the experts on the processor, $DS4_M5_CPU_EXPERTS threads"
fi
echo "NemoChonk: $free MiB free on the card, $DS4_M5_POOL_MIB MiB of experts, second copies $DS4_M5_SHADOW_GIB GiB, $REQUEST_MB MiB for the requests$bus"
if [ "${PRINT:-0}" = 1 ]; then
  echo "pool=$DS4_M5_POOL_MIB most=${DS4_M5_POOL_MAX_MIB:-} mtp=$DS4_M5_MTP_SEED chunk=$PREFILL_CHUNK ctx=$ctx shadow=$DS4_M5_SHADOW_GIB lend=${DS4_M5_LEND:-0} milestones=${DS4_M5_MILESTONES:-0} requests=$REQUEST_MB${DS4_M5_CPU_EXPERTS:+ cpu=$DS4_M5_CPU_EXPERTS}"
  exit 0
fi
exec "$here/scripts/serve-256k.sh" "$model" "$port" "$ctx"
