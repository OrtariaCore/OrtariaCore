# Which card, and what it has left.  Sourced by the launchers; sets card_kind (nvidia, amd), card_free (MiB), card_engine (--cuda, --rocm)
# and, for a Radeon, card_bus: what its bus carries, MB/s (32000: PCIe 4.0 with 16 lanes), or nothing when that is not known.
#   VRAM_FREE_MIB=n    use this instead of asking the card      CARD=nvidia|amd   do not look for the other kind
#   HIP_VISIBLE_DEVICES, ROCR_VISIBLE_DEVICES=n   the Radeon to take (with both, HIP counts among those of ROCR); without them, the one with the most free memory among those the engine
#                      is compiled for: a processor often brings a small one of its own
#   HSA_OVERRIDE_GFX_VERSION=10.3.0   ROCm then takes the card for a gfx1030: never set here, and said aloud when it is (docs/RADEON.md)
# Radeon: read from the kernel driver (amdgpu), nothing of ROCm has to be installed for it.
# The chips that the engine is compiled for (the list of rocm/ds4_amd_chips.h); for another one, says why not.
amd_refusal() {      # generation; nothing is said for a chip that is known
  local name="gfx$(( $1 / 10000 ))$(( $1 / 100 % 100 ))$(printf %x $(( $1 % 100 )))" known="the engine is compiled for RX 6600 to 6950, RX 7600 to 7900, RX 9060 and 9070"
  case "$1" in
  100300|100301|100302|110000|110001|110002|120000|120001) ;;
  100304) echo "$name (RX 6400, 6500) is not supported: its kernels were never compiled nor checked; $known" ;;
  1003??|110003|1105??) echo "$name is the graphics of a processor, without memory of its own; $known" ;;
  1001??) echo "$name (RX 5000) is not supported: the kernels need the instructions of RDNA2 or later; $known" ;;
  9????) echo "$name (Vega, Instinct) is not supported: the kernels are written for waves of 32 lanes, it has waves of 64; $known" ;;
  *) echo "$name is not known: its kernels were never compiled nor checked; $known" ;;
  esac
}
amd_bus() {          # folder of the node, generation: MB/s that the driver gives for the link to the processor, else what the chip can do
  local rate; rate=$(awk '$1=="max_bandwidth"{print $2; exit}' "$1/io_links/0/properties" 2>/dev/null) || rate=
  if [ "${rate:-0}" -gt 0 ]; then echo "$rate"
  else case "$2" in 100302|110002) echo 16000 ;; *) echo 0 ;; esac; fi      # RX 6600 and 7600: 8 lanes of PCIe 4.0; 0: not known
}
amd_cards() {        # one line a card, in the order of ROCm: rank, generation (110000 for gfx1100), free MiB, MiB in all, MB/s of its bus
  local top="${KFD_TOP:-/sys/class/kfd/kfd/topology/nodes}" dri="${DRI_TOP:-/sys/class/drm}" node rank=0 gfx minor all used
  for node in $(ls "$top" 2>/dev/null | sort -n); do
    gfx=$(awk '$1=="gfx_target_version"{print $2}' "$top/$node/properties" 2>/dev/null) || continue
    [ -n "$gfx" ] && [ "$gfx" != 0 ] || continue                     # a processor
    minor=$(awk '$1=="drm_render_minor"{print $2}' "$top/$node/properties")
    all=$(cat "$dri/renderD$minor/device/mem_info_vram_total" 2>/dev/null || echo 0); used=$(cat "$dri/renderD$minor/device/mem_info_vram_used" 2>/dev/null || echo 0)
    echo "$rank $gfx $(( (all - used) >> 20 )) $(( all >> 20 )) $(amd_bus "$top/$node" "$gfx")"
    rank=$(( rank + 1 ))
  done
}
amd_asked() {        # rank of the Radeon that the environment asks for, or nothing
  local hip="${HIP_VISIBLE_DEVICES:-}" all; hip="${hip%%,*}"
  if [ -z "${ROCR_VISIBLE_DEVICES:-}" ]; then echo "$hip"; return; fi
  IFS=, read -ra all <<<"$ROCR_VISIBLE_DEVICES"
  if [[ "${hip:-0}" =~ ^[0-9]+$ ]]; then echo "${all[${hip:-0}]:-none}"; else echo "$hip"; fi
}
amd_pick() {         # rank, free MiB, MB/s and generation of the one to take
  local want; want=$(amd_asked)
  local rank gfx free all bus best= most=-1
  while read -r rank gfx free all bus; do
    if [ -n "$want" ]; then [ "$rank" != "$want" ] || best="$rank $free $bus $gfx"
    elif [ -z "$(amd_refusal "$gfx")" ] && [ "$free" -gt "$most" ]; then best="$rank $free $bus $gfx" most=$free; fi
  done < <(amd_cards)
  [ -z "$best" ] || echo "$best"
}
card_find() {
  card_kind="${CARD:-}"; card_free="${VRAM_FREE_MIB:-}"; card_bus=
  local pick= rank= free= bus= gfx= why= as="${HSA_OVERRIDE_GFX_VERSION:-}"
  if [ -z "$card_kind" ]; then
    if command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits >/dev/null 2>&1; then card_kind=nvidia
    elif [ -n "$card_free" ] && [ -z "$(amd_cards)" ]; then card_kind=nvidia      # no card at all: only the settings are asked for
    else card_kind=amd; fi
  fi
  case "$card_kind" in
  nvidia)
    card_engine=--cuda
    [ -n "$card_free" ] || card_free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "${CUDA_VISIBLE_DEVICES:-0}" | head -n 1) ;;
  amd)
    card_engine=--rocm
    pick=$(amd_pick); read -r rank free bus gfx <<<"$pick" || true
    [ -z "$as" ] || echo "HSA_OVERRIDE_GFX_VERSION=$as is set: ROCm takes the card${gfx:+, a $gfx for the driver,} for that version.  A way out only, never checked: see docs/RADEON.md" >&2
    if [ -n "$pick" ] && [ -z "$as" ]; then
      why=$(amd_refusal "$gfx"); [ -z "$why" ] || { echo "card $rank: $why" >&2; return 1; }
    fi
    [ -n "$card_free" ] || card_free="$free"
    [ "${bus:-0}" = 0 ] || card_bus=$bus
    if [ -z "$card_free" ]; then
      echo "no card: neither nvidia-smi nor a Radeon that the engine is compiled for, among those that the kernel driver (amdgpu) shows" >&2
      amd_cards | while read -r rank gfx free all bus; do why=$(amd_refusal "$gfx"); [ -z "$why" ] || echo "  card $rank: $why" >&2; done
      return 1
    fi
    if [ -n "$pick" ] && [ -z "${HIP_VISIBLE_DEVICES:-}${ROCR_VISIBLE_DEVICES:-}" ]; then export HIP_VISIBLE_DEVICES="$rank"; fi
    [ -r /dev/kfd ] && [ -w /dev/kfd ] || [ -n "${KFD_TOP:-}" ] || echo "/dev/kfd cannot be opened: this user must be in the groups render and video" >&2 ;;
  *) echo "CARD: nvidia or amd" >&2; return 1 ;;
  esac
}
# Memory that the limits of a control group (a container, a service) and of the ones above it leave, MiB, the pages of files being given back; nothing
# without a limit.  Arguments: its folder, the folder at the top.
group_left() {
  local dir="$1" limit used files left least=
  while :; do
    limit=$(cat "$dir/memory.max" 2>/dev/null || echo max); used=$(cat "$dir/memory.current" 2>/dev/null || echo "")
    if [ "$limit" != max ] && [ -n "$used" ]; then
      files=$(awk '/^(active|inactive)_file /{s+=$2} END{printf "%.0f", s}' "$dir/memory.stat" 2>/dev/null || echo 0)
      left=$(( (limit - used + files) >> 20 )); [ "$left" -gt 0 ] || left=0
      if [ -z "$least" ] || [ "$left" -lt "$least" ]; then least=$left; fi
    fi
    [ "$dir" != "$2" ] && [ "${dir%/*}" != "$dir" ] || break
    dir="${dir%/*}"
  done
  echo "$least"
}
