#!/usr/bin/env bash
# Qwen4-35B-A3B (GSQ-RCO IQ3_XXS, two files): settings chosen from the free memory of the card and from the RAM.
# Usage: scripts/serve-qwen4-auto.sh <model-00001-of-00002.gguf> [port] [ctx]
#   VRAM_FREE_MIB=n  use this instead of asking the card
#   MEMCAP=24G|11G   RAM cap of the server, file cache included (cgroup, needs systemd --user); default: no cap
#   DRAFT=file       DFlash2 draft (safetensors); default: dflash2.safetensors beside the model; DRAFT=off: none
#   VISION=file      image encoder; default: mmproj-Qwen4-35B-A3B-BF16.gguf beside the model, when it is there; VISION=off: no images.
#                    It stays in its file: nothing of it is on the card, and text is as without it, until an image comes.  The image is
#                    read between two answers, in at most 180 MiB of the card, free or lent by the prompts, on every size of card
#   DS4_QWEN4_MTP=0|1  with the draft, the predictor of the model (blk.40) proposes too, and the faster one on this text goes on;
#                    default: 1 on cards of 24 and 16 GB (0.5 GiB of the card, same answers), 0 on 12 and 8 GB
#                    and with less than 15300 MiB free: it no longer fits beside all the experts.
#                    On the texts of the settings, 8 pairs of answers a kind, against DFlash2 alone:
#                      16 GB  prose +14 %, code -2 %; its experts lend their place to the prompts, which go layer by layer as without it
#                      12 GB  prose -2 %, code 0 %: not chosen
#                       8 GB  prose +2 %, code -9 %
#   PROFILE=file     how often each expert is used, for cards that cannot hold them all; default: assets/qwen4-experts.bin
#   NGRAMS=ram|disk  n-gram table (10.7 GiB) in RAM or read from the disk; default: from the RAM that is left
#   PLE_CACHE=n      MiB of RAM for the rows of that table read from the disk; default 0: the kernel keeps the pages
#                    just as well, and the answers of the tests were 2 % slower with it
#   CHUNK=n          tokens of a prompt read at once, at most
#                    Longer prompts go layer by layer on every card, 4096 to 8192 tokens at once:
#                    DS4_QWEN4_LAYER_MAJOR=n sets how many, 0 turns it off
#   LEND=0|1         prompts take their scratch from places of experts, which wait in RAM meanwhile; default: 1 on cards that
#                    cannot hold all the experts, when the RAM has room for that
#   Radeon (RX 6600 to 9070): found when there is no GeForce, see scripts/card.sh; same settings for the same memory, not measured yet,
#                    but for what stays free of the card at the worst moment: at least 512 MiB, where a GeForce keeps 490, or 96 with all the
#                    experts on it.  Up to 128 MiB more of the experts are then in RAM.  DS4_QWEN4_SPARE_MIB=n: a reserve of your own (the engine: 512 on a Radeon, 384 else)
#                    DS4_QWEN4_GRAPHS=1 records the passes with hipGraph (off); DS4_AMD_BLOCK=64|128|256: see rocm/ds4_amd_tiles.cuh
# The settings were measured on a 3090 with the rest of its memory taken away, not on real smaller cards.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
model="${1:?usage: $0 <model-00001-of-00002.gguf> [port] [ctx]}"
port="${2:-8080}"
. "$here/scripts/card.sh"
card_find; free=$card_free
more=0; [ "$card_kind" != amd ] || [ -n "${DS4_QWEN4_SPARE_MIB:-}" ] || more=128       # spare_kept in ds4.c
if   [ "$free" -ge 21500 ]; then chunk=2048 ctx=262144 cached=0
elif [ "$free" -ge 15300 ]; then chunk=2048 ctx=32768  cached=0      # the engine shortens it until all the experts and the predictor fit
elif [ "$free" -ge 14000 ]; then chunk=1024 ctx=32768  cached=0
elif [ "$free" -ge 10500 ]; then chunk=512  ctx=32768  cached=1
elif [ "$free" -ge 8700 ] && [ "$card_kind" = amd ]; then chunk=512 ctx=32768 cached=1       # 10 GB (RX 6700): the context of 12 GB, the RAM of 8 GB
elif [ "$free" -ge $(( 6300 + more )) ]; then chunk=512 ctx=16384 cached=1
else echo "$free MiB free on the card: $(( 6300 + more )) needed" >&2; exit 1; fi
ctx="${3:-$ctx}"; chunk="${CHUNK:-$chunk}"
# From here on all the experts are on the card with the predictor beside them (peak of 15263 MiB, 15359 free).  A little lower the
# server leaves the predictor out, lower still some experts go to the RAM.
whole=15300; [ "$more" = 0 ] || whole=15812       # 512 MiB more stay free: spare_whole in ds4.c

ram=$(awk '/^MemAvailable:/{print int($2/1024)}' /proc/meminfo)
# Without MEMCAP the server stays in this control group (a container, a service), with whoever is there: what its limits leave, the
# pages of files being given back.  With MEMCAP it gets a group of its own.
if [ "${MEMCAP:-off}" = off ]; then
  top="${CGROUP_TOP:-/sys/fs/cgroup}"; at="${CGROUP_AT-$(sed -n 's/^0:://p' /proc/self/cgroup 2>/dev/null)}"
  left=$(group_left "$top${at%/}" "$top"); if [ -n "$left" ] && [ "$left" -lt "$ram" ]; then ram=$left; fi
fi
case "${MEMCAP:-off}" in off) ;; *G) cap=$(( ${MEMCAP%G} * 1024 )); ram=$(( cap < ram ? cap : ram ));; *) echo "MEMCAP: a number of GiB, like 24G" >&2; exit 1;; esac
lend="${LEND:-}"
# what the server takes in RAM without the table, MiB, from the peaks measured on each size of card and rounded up:
# experts on the card; with the ones a card of 12 or 8 GB cannot hold
if   [ "$cached" = 0 ]; then need=$(( free < whole ? 4096 + whole - free : 4096 ))      # and the experts that do not fit
elif [ "$free" -ge 10500 ]; then need=$(( free < 11264 ? 8192 + 11264 - free : 8192 ))      # measured with 11264 MiB of card; 512 of them are the experts that leave it for the predictor
else need=$(( free < 7168 ? 9608 + 7168 - free : 9608 )); fi      # measured with 7168 MiB of card: what a smaller one holds less is in RAM
[ "$cached" = 0 ] || need=$(( need + more ))
places=640      # lent places: up to 542 MiB of scratch and 92 for the second half of the stage, whose experts have a copy in RAM
least=$(( need + 880 ))
[ "$ram" -ge "$least" ] || { echo "$ram MiB of RAM left: $least needed with $free MiB of card" >&2; exit 1; }
[ -n "$lend" ] || { if [ "$cached" = 1 ] && [ "$ram" -ge $(( least + places )) ]; then lend=1; else lend=0; fi; }
[ "$lend" = 0 ] || { export DS4_QWEN4_LEND=1; chunk="${CHUNK:-2048}"; need=$(( need + places )); }
left=$(( ram - need - 1536 ))
# The whole table (10988 MiB) in RAM when it fits; else read from the disk.  It goes before a copy of every expert, which the engine
# makes when there is room: a document the disk had never read then goes 1.6 times faster on 12 GB.
ngrams="${NGRAMS:-}"
[ -n "$ngrams" ] || { if { [ "$cached" = 0 ] && [ "$ram" -ge 20000 ]; } || [ "$left" -ge 10988 ]; then ngrams=ram; else ngrams=disk; fi; }
table=0; [ "$ngrams" != ram ] || table=10988
every=0; [ "$cached" = 0 ] || [ $(( ram - table )) -lt 14848 ] || every=1      # a copy of every expert in RAM
# from the disk, a layer begins with the first chunk whose rows are there: shorter chunks wait less
[ "$ngrams" != disk ] || [ "$chunk" -le 1024 ] || chunk="${CHUNK:-1024}"
rows=0
[ "$ngrams" != disk ] || rows="${PLE_CACHE:-${DS4_QWEN4_PLE_CACHE_MIB:-0}}"
export DS4_QWEN4_PLE_CACHE_MIB="$rows"

if [ "$card_kind" = amd ]; then
  export LD_LIBRARY_PATH="${ROCM_PATH:-/opt/rocm}/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  export GPU_MAX_HW_QUEUES="${GPU_MAX_HW_QUEUES:-8}"       # four by default, and the engine has more streams than that
else export LD_LIBRARY_PATH="${CUDA_HOME:-/usr/local/cuda}/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"; fi
export DS4_CUDA_NO_Q8_F16_CACHE=1
export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-32}"   # copies must not wait behind the kernels
profile="${PROFILE:-$here/assets/qwen4-experts.bin}"
[ ! -f "$profile" ] || export DS4_QWEN4_PROFILE="${DS4_QWEN4_PROFILE:-$profile}"
draft="${DRAFT:-$(dirname "$model")/dflash2.safetensors}"
vision="${VISION:-$(dirname "$model")/mmproj-Qwen4-35B-A3B-BF16.gguf}"
if [ "$vision" = off ] || { [ -z "${VISION:-}" ] && [ ! -f "$vision" ]; }; then vision=
elif [ ! -f "$vision" ]; then echo "image encoder not found: $vision (VISION=off: without images)" >&2; exit 1; fi

cmd=("${BIN:-$here/ds4-server}" "$card_engine" -m "$model" -c "$ctx" --prefill-chunk "$chunk" --host 127.0.0.1 --port "$port" --request-memory-mb "${REQUEST_MB:-256}")
if [ "$draft" != off ] && [ -f "$draft" ]; then
  cmd+=(--mtp-model "$draft")
  if [ "$free" -ge "$whole" ]; then
    export DS4_QWEN4_MTP="${DS4_QWEN4_MTP:-1}"
  elif [ "$free" -ge 10500 ]; then export DS4_QWEN4_MTP="${DS4_QWEN4_MTP:-0}"
  elif [ "$every" = 0 ] && [ "${DS4_QWEN4_MTP:-0}" != 0 ]; then
    echo "DS4_QWEN4_MTP=$DS4_QWEN4_MTP ignored: with $free MiB of card and no copy of every expert in RAM, the predictor would take the place of too many experts" >&2
    export DS4_QWEN4_MTP=0
  fi
else draft=none; fi
[ -z "$vision" ] || cmd+=(--vision "$vision")
[ "$ngrams" != ram ] || cmd+=(--ngrams-in-ram)
echo "Qwen4: $free MiB free on the card, $ram MiB of RAM, context $ctx, prompts by $chunk (lent places: $lend), n-grams: $ngrams (cache: $rows MiB), draft: $draft, predictor: ${DS4_QWEN4_MTP:-0}, images: ${vision:-no}"
if [ "${MEMCAP:-off}" != off ]; then exec systemd-run --user --scope --quiet -p MemoryMax="$MEMCAP" -p MemorySwapMax=0 "${cmd[@]}"; fi
exec "${cmd[@]}"
