#!/usr/bin/env bash
# The launchers of Qwen4 and NemoChonk on Radeon cards that are made up: the files of the kernel driver, no card.  Same settings as a GeForce of that size.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"; dir="$(mktemp -d)"; trap 'rm -r "$dir"' EXIT; bad=0
touch "$dir/m.gguf"; mkdir -p "$dir/bin" "$dir/top"; ln -s /bin/echo "$dir/bin/engine"
printf '#!/bin/sh\nexit 9\n' > "$dir/bin/nvidia-smi"; chmod +x "$dir/bin/nvidia-smi"        # installed, and without a card
card() {       # node, generation (0: processor), MiB in all, MiB taken, MB/s of the bus (none: the driver does not say)
  mkdir -p "$dir/kfd/$1" "$dir/dri/renderD$((128 + $1))/device"
  printf 'simd_count 1\ngfx_target_version %d\ndrm_render_minor %d\n' "$2" $((128 + $1)) > "$dir/kfd/$1/properties"
  echo $(( $3 << 20 )) > "$dir/dri/renderD$((128 + $1))/device/mem_info_vram_total"; echo $(( $4 << 20 )) > "$dir/dri/renderD$((128 + $1))/device/mem_info_vram_used"
  [ -z "${5:-}" ] || { mkdir -p "$dir/kfd/$1/io_links/0"; printf 'type 2\nmin_bandwidth 312\nmax_bandwidth %d\n' "$5" > "$dir/kfd/$1/io_links/0/properties"; }
}
unset HSA_OVERRIDE_GFX_VERSION DS4_M5_CPU_EXPERTS
run() { env -u HIP_VISIBLE_DEVICES -u ROCR_VISIBLE_DEVICES PATH="$dir/bin:$PATH" KFD_TOP="$dir/kfd" DRI_TOP="$dir/dri" CGROUP_TOP="$dir/top" CGROUP_AT= DRAFT=off BIN=/bin/echo "$@" bash "$here/scripts/serve-qwen4-auto.sh" "$dir/m.gguf" 2>&1 || true; }
says() { if [[ "$2" == *"$3"* ]]; then echo "ok   $1"; else echo "FAIL $1: $2 (expected: $3)"; bad=1; fi; }
ram=$(awk '/^MemAvailable:/{print int($2/1024)}' /proc/meminfo)
# size, MiB taken by a screen, context, the biggest chunk of a prompt
while read -r gib taken ctx; do
  rm -rf "$dir/kfd" "$dir/dri"; card 0 0 0 0; card 1 110000 $(( gib*1024 - 16 )) "$taken"
  free=$(( gib*1024 - 16 - taken )); out=$(run)
  if [[ "$out" == *"of RAM left"* ]]; then echo "left out: $gib GB, not enough RAM free here"; continue; fi
  says "$gib GB: $ctx tokens" "$out" "Qwen4: $free MiB free on the card"; says "  context" "$out" "-c $ctx"; says "  engine" "$out" "--rocm"
  # and a GeForce with as much free memory is given the same line, but for the engine
  same=$(run CARD=nvidia VRAM_FREE_MIB=$free); a=$(echo "$out" | sed 's/, [0-9]* MiB of RAM//; s/--rocm/X/'); b=$(echo "$same" | sed 's/, [0-9]* MiB of RAM//; s/--cuda/X/')
  says "  as on GeForce" "$a" "$b"
done <<'T'
8 300 16384
12 300 32768
16 300 32768
20 300 32768
24 300 262144
32 300 262144
T
rm -rf "$dir/kfd" "$dir/dri"; card 0 0 0 0; card 1 100306 512 30; card 2 110000 24560 9000; card 3 120001 16304 200
pick() { env -u HIP_VISIBLE_DEVICES -u ROCR_VISIBLE_DEVICES PATH="$dir/bin:$PATH" KFD_TOP="$dir/kfd" DRI_TOP="$dir/dri" "$@" bash -c '. "$0/scripts/card.sh"; card_find; echo "$card_kind $card_free ${HIP_VISIBLE_DEVICES:-}"' "$here" 2>&1 || true; }
says "the one with the most free memory, not the one of the processor" "$(pick)" "amd 16104 2"
says "the one that is asked for" "$(pick HIP_VISIBLE_DEVICES=1)" "amd 15560 1"
says "ROCR_VISIBLE_DEVICES alone" "$(pick ROCR_VISIBLE_DEVICES=1)" "amd 15560"
says "HIP counts among the cards of ROCR" "$(pick ROCR_VISIBLE_DEVICES=2,1 HIP_VISIBLE_DEVICES=1)" "amd 15560 1"
says "a card that ROCR does not show" "$(pick ROCR_VISIBLE_DEVICES=2 HIP_VISIBLE_DEVICES=1)" "no card"
says "nvidia-smi without a card, free memory given" "$(pick VRAM_FREE_MIB=9000)" "amd 9000 2"
rm -rf "$dir/kfd" "$dir/dri"; card 0 0 0 0; card 1 100306 512 30
says "no card the engine knows" "$(pick)" "no card"; says "  and why" "$(pick)" "gfx1036 is the graphics of a processor"
# the chips of the engine, each one found; the others refused with a reason, asked for or not
for gfx in 100300 100301 100302 110000 110001 110002 120000 120001; do rm -rf "$dir/kfd" "$dir/dri"; card 0 0 0 0; card 1 $gfx 8176 176; says "chip $gfx" "$(pick)" "amd 8000 0"; done
while read -r gfx reason; do
  rm -rf "$dir/kfd" "$dir/dri"; card 0 0 0 0; card 1 "$gfx" 8176 176; says "chip $gfx refused" "$(pick)" "$reason"; says "  asked for" "$(pick HIP_VISIBLE_DEVICES=0)" "card 0: gfx"
done <<'T'
100304 gfx1034 (RX 6400, 6500) is not supported: its kernels were never compiled nor checked
101000 gfx10
100100 gfx1010 (RX 5000) is not supported: the kernels need the instructions of RDNA2
110501 gfx1151 is the graphics of a processor
90010 gfx90a (Vega, Instinct) is not supported
130000 gfx1300 is not known
T
# HSA_OVERRIDE_GFX_VERSION is never set by the launchers, and never goes unsaid
rm -rf "$dir/kfd" "$dir/dri"; card 0 0 0 0; card 1 100301 10224 200
says "another version for ROCm: said" "$(pick HSA_OVERRIDE_GFX_VERSION=10.3.0)" "HSA_OVERRIDE_GFX_VERSION=10.3.0 is set: ROCm takes the card, a 100301 for the driver, for that version"
[ -z "$(grep -n 'export HSA_OVERRIDE\|^ *HSA_OVERRIDE_GFX_VERSION=' "$here"/scripts/*.sh)" ] && echo "ok   no launcher sets it" || { echo "FAIL a launcher sets HSA_OVERRIDE_GFX_VERSION"; bad=1; }
printf '#!/bin/sh\necho 23000\n' > "$dir/bin/nvidia-smi"; card 2 110000 24560 9000
says "a GeForce first" "$(pick)" "nvidia 23000"
# NemoChonk: the weights by the size of the card, then the settings and the environment the server is given
printf '#!/bin/sh\nexit 9\n' > "$dir/bin/nvidia-smi"
mkdir "$dir/nemo"; truncate -s 34760000000 "$dir/nemo/n-IQ2_S.gguf"; truncate -s 28850000000 "$dir/nemo/n-IQ2_XXS.gguf"
printf '#!/bin/sh\necho "args $*"; env | sort\n' > "$dir/bin/server"; chmod +x "$dir/bin/server"
nemo() { env -u HIP_VISIBLE_DEVICES -u ROCR_VISIBLE_DEVICES PATH="$dir/bin:$PATH" KFD_TOP="$dir/kfd" DRI_TOP="$dir/dri" MEMCAP=off BIN="$dir/bin/server" "$@" bash "$here/scripts/serve-auto.sh" "$dir/nemo" 2>&1 || true; }
while read -r gib kind pool ctx; do
  rm -rf "$dir/kfd" "$dir/dri"; card 0 0 0 0; card 1 110000 $(( gib*1024 - 16 )) 100
  out=$(nemo); free=$(( gib*1024 - 116 ))
  says "NemoChonk, $gib GB: $kind" "$out" "n-$kind.gguf -c $ctx"; says "  experts on the card" "$out" "DS4_M5_POOL_MIB=$pool"; says "  engine" "$out" "args --rocm"; says "  queues" "$out" "GPU_MAX_HW_QUEUES=8"
  [ "$gib" != 20 ] || continue            # no GeForce of that size to compare with
  keep() { grep -E '^(args|DS4_|PREFILL|REQUEST)' | sed 's/--rocm/X/; s/--cuda/X/'; }
  says "  as on GeForce" "$(keep <<<"$out")" "$(nemo CARD=nvidia VRAM_FREE_MIB=$free | keep)"
done <<'T'
8 IQ2_XXS 2500 131072
12 IQ2_XXS 6600 131072
16 IQ2_S 9300 262144
20 IQ2_S 13700 262144
24 IQ2_S 17850 262144
32 IQ2_S 26152 262144
T
rm -rf "$dir/kfd" "$dir/dri"; card 0 0 0 0; card 1 110000 6000 100
says "NemoChonk, 6 GB" "$(nemo)" "6700 needed"
# the packed files as they are called here, small letters and no line below; the older packing beside them; two that could be meant
mkdir "$dir/own"; for f in nano-iq2s-m5r2 nano-iq2s-m5r N-IQ2_S; do truncate -s 34760000000 "$dir/own/$f.gguf"; done
for f in nano-iq2xxs-m5r2 N-IQ2_XXS; do truncate -s 28850000000 "$dir/own/$f.gguf"; done
own() { env -u HIP_VISIBLE_DEVICES -u ROCR_VISIBLE_DEVICES CARD=nvidia VRAM_FREE_MIB="$1" BIN="$dir/bin/server" MEMCAP=off bash "$here/scripts/serve-auto.sh" "$dir/own" 2>&1 || true; }
says "packed IQ2_S, small letters" "$(own 24000)" "own/nano-iq2s-m5r2.gguf"; says "packed IQ2_XXS, small letters" "$(own 11500)" "own/nano-iq2xxs-m5r2.gguf"
truncate -s 34760000000 "$dir/own/other-iq2s-m5r2.gguf"; says "two that could be meant" "$(own 24000)" "several IQ2_S weights"
# Qwen4 keeps more of a Radeon free: the experts that leave go to the RAM, which is counted; a reserve of one's own is left alone
rm -rf "$dir/kfd" "$dir/dri"; card 0 0 0 0; card 1 110002 8176 200; mkdir -p "$dir/small"; echo $(( 8000 << 20 )) > "$dir/small/memory.max"; echo 0 > "$dir/small/memory.current"
tight() { env -u HIP_VISIBLE_DEVICES -u ROCR_VISIBLE_DEVICES PATH="$dir/bin:$PATH" KFD_TOP="$dir/kfd" DRI_TOP="$dir/dri" CGROUP_TOP="$dir/small" CGROUP_AT= DRAFT=off BIN=/bin/echo "$@" bash "$here/scripts/serve-qwen4-auto.sh" "$dir/m.gguf" 2>&1 || true; }
says "Qwen4, 8 GB, RAM for the reserve" "$(tight)" "10616 needed"; says "  a reserve of one's own" "$(tight DS4_QWEN4_SPARE_MIB=384)" "10488 needed"; says "  GeForce" "$(tight CARD=nvidia VRAM_FREE_MIB=7976)" "10488 needed"
# 10 GB (RX 6700): more than the settings of 8 GB, for both models
rm -rf "$dir/kfd" "$dir/dri"; card 0 0 0 0; card 1 100301 10224 200
out=$(nemo); says "NemoChonk, 10 GB: IQ2_XXS" "$out" "n-IQ2_XXS.gguf -c 131072"; says "  experts on the card" "$out" "DS4_M5_POOL_MIB=4548"
out=$(run); [[ "$out" == *"of RAM left"* ]] && echo "left out: Qwen4, 10 GB, not enough RAM free here" || says "Qwen4, 10 GB" "$out" "-c 32768"
# the bus: 8 lanes for these two chips when the driver says nothing, else what it says; a wide one changes nothing
printf 'flags : avx2 fma\n' > "$dir/avx2"; printf 'flags : sse2\n' > "$dir/old"; printf '#!/bin/sh\necho 6\n' > "$dir/bin/nproc"; chmod +x "$dir/bin/nproc"
while read -r gfx gib bus file more cpu; do
  rm -rf "$dir/kfd" "$dir/dri"; card 0 0 0 0; card 1 "$gfx" $(( gib*1024 - 16 )) 100 ${bus#-}
  out=$(nemo CPUINFO="$dir/$file" ${more#-} | grep -c '^DS4_M5_CPU_EXPERTS='$cpu'$') || true
  [ "$cpu" != - ] || { out=$(nemo CPUINFO="$dir/$file" ${more#-} | grep -c '^DS4_M5_CPU_EXPERTS=[1-9]') || true; out=$(( out == 0 )); }
  says "bus of $gfx, $gib GB, ${bus#-} MB/s, $file $more: threads $cpu" "$out" 1
done <<'T'
100302 8 - avx2 - 6
110002 8 - avx2 - 6
110002 16 16000 avx2 - 6
110002 8 32000 avx2 - -
100301 10 32000 avx2 - -
100301 12 8000 avx2 - 6
100301 10 - avx2 - -
100302 8 16000 old - -
100302 8 16000 avx2 DS4_M5_CPU_EXPERTS=0 0
T
says "  said" "$(rm -rf "$dir/kfd"; card 0 0 0 0; card 1 100302 8176 100 16000; nemo CPUINFO="$dir/avx2")" "bus of 16 GB/s: part of the experts on the processor, 6 threads"
rm "$dir/bin/nproc"
rm "$dir/nemo/n-IQ2_XXS.gguf"; rm -rf "$dir/kfd" "$dir/dri"; card 0 0 0 0; card 1 110000 8176 100
says "NemoChonk, 8 GB: the smaller weights are not there" "$(nemo)" "no *IQ2_XXS*.gguf"
[ "$bad" = 0 ] && echo "Qwen4 and NemoChonk on Radeon: PASS" || { echo "Qwen4 and NemoChonk on Radeon: FAIL"; exit 1; }
