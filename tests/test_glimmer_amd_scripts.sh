#!/usr/bin/env bash
# The launcher for Radeon over an imitated /sys: each size of card, a card it does not know, a card already used.  No card.
set -u
here="$(cd "$(dirname "$0")/.." && pwd)"; d="$(mktemp -d)"; trap 'rm -rf "$d"' EXIT; bad=0
node() { # number, gfx version, MiB, MiB used
  mkdir -p "$d/kfd/$1" "$d/drm/renderD$((128 + $1))/device"
  printf 'simd_count %d\ngfx_target_version %d\ndrm_render_minor %d\n' "$([ "$2" = 0 ] && echo 0 || echo 96)" "$2" $((128 + $1)) > "$d/kfd/$1/properties"
  echo $(($3*1048576)) > "$d/drm/renderD$((128 + $1))/device/mem_info_vram_total"; echo $(($4*1048576)) > "$d/drm/renderD$((128 + $1))/device/mem_info_vram_used"
}
try() { # what must be said, returned code, arguments and variables
  local want="$1" rc="$2" out r; shift 2
  out="$(env -u HIP_VISIBLE_DEVICES -u ROCR_VISIBLE_DEVICES -u HSA_OVERRIDE_GFX_VERSION -u CTX DS4_SYS_KFD="$d/kfd" DS4_SYS_DRM="$d/drm" DRY_RUN=1 "$@" 2>&1)"; r=$?
  if [ "$r" = "$rc" ] && [[ "$out" == *"$want"* ]]; then echo "ok   $out"; else echo "FAIL returned $r, not $rc: $out"; bad=1; fi
}
s="$here/scripts/serve-glimmer-radeon.sh"
fresh() { rm -rf "$d/kfd" "$d/drm"; node 0 0 0 0; }
try "no Radeon card" 1 "$s"
fresh; node 1 110000 24560 300;  try "24260 MiB free of 24560, version for 24 GB, context 1048576" 0 "$s"
try "version for 16 GB, context 262144" 0 "$here/scripts/serve-glimmer-radeon-16gb.sh"; try "context 32768" 0 env CTX=32768 "$s"
fresh; node 1 110000 20464 100;  try "version for 16 GB, context 262144" 0 "$s"
fresh; node 1 120001 16304 3000; try "13304 MiB free of 16304, version for 12 GB" 0 "$s"; try "version for 16 GB" 0 "$s" 16
fresh; node 1 110000 24560 9000; try "version for 16 GB instead of 24" 0 "$s"
fresh; node 1 110001 12272 3000; try "needs 10983 at least" 1 "$s"
fresh; node 1 110000 24560 20; node 2 110001 12272 20; try "Radeon card 1: 12252" 0 env ROCR_VISIBLE_DEVICES=1 "$s"; try "Radeon card 0: 24540" 0 env ROCR_VISIBLE_DEVICES=1,0 HIP_VISIBLE_DEVICES=1 "$s"
fresh; node 1 120001 16304 1000; try "15304 MiB free of 16304, version for 16 GB" 0 "$s"
fresh; node 1 100300 16368 20;   try "version for 16 GB" 0 "$s"
fresh; node 1 110001 12272 20;   try "version for 12 GB, context 65536" 0 "$s"
fresh; node 1 120000 8176 20;    try "needs a card of 12 GB at least" 1 "$s"
fresh; node 1 110002 16368 20;   try "version for 16 GB, context 262144" 0 "$s"
fresh; node 1 100301 12272 20;   try "version for 12 GB, context 65536" 0 "$s"
fresh; node 1 100301 10224 20;   try "this card has 10224 MiB of memory: Muse Glimmer 1.5 30B needs a card of 12 GB at least" 1 "$s"
fresh; node 1 100302 8176 20;    try "needs a card of 12 GB at least" 1 "$s"
fresh; node 1 110002 8176 20;    try "needs a card of 12 GB at least" 1 "$s"
fresh; node 1 100304 4080 20;    try "gfx1034 (RX 6400, 6500) is not supported: its kernels were never compiled nor checked" 1 "$s"
fresh; node 1 100306 512 20; node 2 110000 24560 20; try "Radeon card 1:" 0 "$s"; try "does not run on card 0" 1 env HIP_VISIBLE_DEVICES=0 "$s"; try "there are 2, from 0" 1 env HIP_VISIBLE_DEVICES=5 "$s"
# the libraries of ROCm stay first in what the server is given
mkdir -p "$d/t/scripts" "$d/t/models"; cp "$here"/scripts/{card,serve-glimmer,serve-glimmer-radeon}.sh "$d/t/scripts/"; for f in m d v; do touch "$d/t/$f"; done
printf '#!/bin/sh\necho "libs $LD_LIBRARY_PATH"\n' > "$d/t/ds4-server"; chmod +x "$d/t/ds4-server"; fresh; node 1 110000 24560 20
try "libs /opt/rocm-x/lib" 0 env DRY_RUN= CUDA_HOME=/cuda-x ROCM_PATH=/opt/rocm-x MODEL="$d/t/m" DRAFT="$d/t/d" VISION="$d/t/v" "$d/t/scripts/serve-glimmer-radeon.sh"
[ "$bad" = 0 ] && echo PASS || echo FAIL; exit "$bad"
