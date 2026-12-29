#!/usr/bin/env bash
# Muse Glimmer 1.5 30B on a Radeon card with ROCm: RX 6600 to 6950, RX 7600 to 7900, RX 9060 to 9070, from 12 GB on.
# Built with 'make radeon ROCM_ARCH=gfx1100' (the name of the card in rocminfo), or 'make radeon-glimmer' for this model only.
# Usage: scripts/serve-glimmer-radeon.sh           the version for the memory of the card: 24, 16 or 12 GB; a card of 20 GB takes
#                                                  the one of 16 GB, one of 8 or 10 GB is refused
#        scripts/serve-glimmer-radeon.sh 24|16|12  that version, whatever the card
#   HIP_VISIBLE_DEVICES=0   which card, when there are several (ROCR_VISIBLE_DEVICES too); otherwise the largest one that Glimmer knows
#   DRY_RUN=1               says what it would start, and stops
#   ROCM_PATH=/opt/rocm     where ROCm is
# The other variables and arguments are those of serve-glimmer.sh, serve-glimmer-16gb.sh and serve-glimmer-12gb.sh, and so is the
# context of each version.  The GPU memory they need was measured on GeForce cards; ROCm may keep more for itself.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
. "$here/scripts/card.sh"                       # amd_refusal: the chips, and why not another one
sys="${DS4_SYS_KFD:-/sys/class/kfd/kfd/topology/nodes}"; drm="${DS4_SYS_DRM:-/sys/class/drm}"      # elsewhere in the test
prop() { awk -v k="$2" '$1 == k {print $2}' "$sys/$1/properties"; }
mib() { [ -r "$1" ] && echo $(($(cat "$1")/1048576)) || echo 0; }
nodes=()                                        # as HIP counts them: the nodes of the kernel driver that have a GPU
for n in $(ls "$sys" 2>/dev/null | sort -n); do
  [ -r "$sys/$n/properties" ] || continue
  simd="$(prop "$n" simd_count)"; [ "${simd:-0}" -gt 0 ] && nodes+=("$n")
done
want="${1:-}"; case "$want" in 24|16|12) shift ;; *) want= ;; esac
if [ "${#nodes[@]}" = 0 ] && [ -n "$want" ] && [ -r /dev/kfd ]; then   # a container may hide what the driver says: the server asks HIP
  echo "the driver does not show its cards here: their memory is not checked" >&2; pick="$(amd_asked)"; pick="${pick:-0}" free="?" total="?"
else
  [ "${#nodes[@]}" -gt 0 ] || { echo "no Radeon card that ROCm can use: is the amdgpu driver loaded, and may this user open /dev/kfd (groups render, video)?" >&2; exit 1; }
  why() { [ -n "${HSA_OVERRIDE_GFX_VERSION:-}" ] || amd_refusal "$(prop "$1" gfx_target_version)"; }
  knows() { [ -z "$(why "$1")" ]; }
  [ -z "${HSA_OVERRIDE_GFX_VERSION:-}" ] || echo "HSA_OVERRIDE_GFX_VERSION=$HSA_OVERRIDE_GFX_VERSION is set: ROCm takes the cards for that version.  A way out only, never checked: see docs/RADEON.md" >&2
  vram() { echo "$drm/renderD$(prop "$1" drm_render_minor)/device/mem_info_vram_$2"; }
  pick="$(amd_asked)"
  if [ -z "$pick" ]; then                         # the largest card that Glimmer knows: a processor with graphics counts as a card
    best=0
    for i in "${!nodes[@]}"; do
      knows "${nodes[$i]}" || continue
      m="$(mib "$(vram "${nodes[$i]}" total)")"; if [ "$m" -gt "$best" ]; then best=$m; pick=$i; fi
    done
    [ -n "$pick" ] || { echo "Glimmer does not run on this card:" >&2; for i in "${!nodes[@]}"; do echo "  card $i: $(why "${nodes[$i]}")" >&2; done; exit 1; }
    export HIP_VISIBLE_DEVICES="$pick"
  fi
  if ! [[ "$pick" =~ ^[0-9]+$ ]] || [ "$pick" -ge "${#nodes[@]}" ]; then
    echo "card $pick was asked for (HIP_VISIBLE_DEVICES, ROCR_VISIBLE_DEVICES), there are ${#nodes[@]}, from 0" >&2; exit 1
  fi
  node="${nodes[$pick]}"
  knows "$node" || { echo "Glimmer does not run on card $pick: $(why "$node")" >&2; exit 1; }
  total="$(mib "$(vram "$node" total)")"; free=$((total - $(mib "$(vram "$node" used)")))
  [ "$total" -gt 0 ] || { echo "the memory of card $pick cannot be read in $(vram "$node" total)" >&2; exit 1; }
fi
if [ -z "$want" ]; then                          # a card shows a little less than its name says
  if [ "$total" -ge 23000 ]; then want=24
  elif [ "$total" -ge 15300 ]; then want=16
  elif [ "$total" -ge 11300 ]; then want=12
  else echo "this card has $total MiB of memory: Muse Glimmer 1.5 30B needs a card of 12 GB at least" >&2; exit 1; fi
  # what the versions for 16 and 12 GB take in all: 15302 and 10983 MiB (measured on GeForce cards).  The one for 24 GB refuses
  # a context that does not fit and says what is missing (CTX=auto finds one); under 20000 MiB free the smaller one is the better choice.
  size=$want
  [ "$want" != 24 ] || [ "$free" -ge 20000 ] || want=16
  [ "$want" != 16 ] || [ "$free" -ge 15302 ] || want=12
  [ "$free" -ge 10983 ] || { echo "$free MiB free of $total on this card: Muse Glimmer 1.5 30B needs 10983 at least.  What else uses it?" >&2; exit 1; }
  [ "$want" = "$size" ] || echo "only $free MiB of this card are free: the version for $want GB instead of $size" >&2
fi
dir="${MODELS:-$here/models}"
case "$want" in
  24) file=Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf;    ctx=1048576 ;;
  16) file=Muse-Glimmer-1.5-30B-Ortaria-16GB.gguf;  ctx=262144 ;;
  12) file=Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf;    ctx=65536 ;;
esac
echo "Radeon card $pick: $free MiB free of $total, version for $want GB, context ${CTX:-$ctx}" >&2
[ -z "${DRY_RUN:-}" ] || exit 0
export MODEL="${MODEL:-$dir/$file}" CTX="${CTX:-$ctx}"
export GLIMMER_ROCM=1 LD_LIBRARY_PATH="${ROCM_PATH:-/opt/rocm}/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
[ -x "$here/ds4-server" ] || { echo "ds4-server not found: run 'make radeon ROCM_ARCH=gfx1100' first, with the name of your card" >&2; exit 1; }
exec "$here/scripts/serve-glimmer.sh" "$@"
