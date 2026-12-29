#!/usr/bin/env bash
# Puts the trial of a RX 7900 together: programs, the libraries they need, texts, script.  No source goes in.  Run where ROCm is installed.
#   assemble.sh OUT BUILT PROBES GGML FORCED PROBS GLIMMER COMMIT LINES7 LINES15 LINES30
#   BUILT    tree after `make radeon glimmer-amd-check glimmer-amd-pass ROCM_ARCH=gfx1100 NATIVE_CPU_FLAG=-march=x86-64-v3`, with tests/test_qwen4_run
#   PROBES   sonde, sonde-lds, sonde-points, sonde-nemo, test_m5_iq, test_m5_half, test_qwen4_draft, compare
#   GLIMMER  a directory with requetes/ (the questions) and ref/ (weights cut to two layers, and what the processor answered)
#   GGML     directory of libggml-base.so.1      FORCED, PROBS  forced tokens, and what a GeForce answered
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"; root="$(cd "$here/../.." && pwd)"
out="$1" built="$2" probes="$3" ggml="$4" forced="$5" probs="$6" glimmer="$7" commit="$8"; shift 8
rocm="$(readlink -f "${ROCM_PATH:-/opt/rocm}")"; sys=/lib/x86_64-linux-gnu; strip="$rocm/llvm/bin/llvm-strip"
mkdir -p "$out"/{bin,prog,lib/rocblas/library,lib/hipblaslt/library,textes,ref/glimmer,scripts,assets}
for p in ds4 ds4-server glimmer-amd-check glimmer-amd-pass tests/test_qwen4_run; do "$strip" --strip-debug -o "$out/prog/$(basename $p)" "$built/$p"; done
for p in sonde sonde-lds sonde-points sonde-nemo test_m5_iq test_m5_half test_qwen4_draft compare; do "$strip" --strip-debug -o "$out/prog/$p" "$probes/$p"; done
for p in "$out"/prog/*; do
  chmod 755 "$p"
  cat > "$out/bin/$(basename "$p")" <<'W'
#!/bin/sh
# le programme avec les bibliothèques de ce dossier
d="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"
export ROCBLAS_TENSILE_LIBPATH="$d/lib/rocblas/library" HIPBLASLT_TENSILE_LIBPATH="$d/lib/hipblaslt/library"
exec "$d/lib/ld-linux-x86-64.so.2" ${ESSAI_LIBS_AVANT:+--preload "$ESSAI_LIBS_AVANT/libamdhip64.so.7"} --library-path "${ESSAI_LIBS_AVANT:+$ESSAI_LIBS_AVANT:}$d/lib" "$d/prog/$(basename "$0")" "$@"
W
  chmod 755 "$out/bin/$(basename "$p")"
done
for l in libhipblas.so.3 libhipblaslt.so.1 librocblas.so.5 libamdhip64.so.7 librocsolver.so.0 libroctx64.so.4 librocroller.so.1 librocprofiler-register.so.0 libhsa-runtime64.so.1 \
         libamd_comgr.so.3 libhsa-amd-aqlprofile64.so.1; do cp -Lu "$rocm/lib/$l" "$out/lib/$l"; done
for l in libelf.so.1 libdrm.so.2 libdrm_amdgpu.so.1 libnuma.so.1 libz.so.1 libzstd.so.1 libgomp.so.1 libstdc++.so.6 libgcc_s.so.1 libc.so.6 libm.so.6 libmvec.so.1 libpthread.so.0 libdl.so.2 librt.so.1; do cp -Lu "$sys/$l" "$out/lib/$l"; done
cp -Lu /lib64/ld-linux-x86-64.so.2 "$out/lib/"; chmod 755 "$out/lib/ld-linux-x86-64.so.2"
cp -L "$ggml/libggml-base.so.1" "$out/lib/libggml-base.so.1"
# of the kernels of rocBLAS and hipBLASLt, only those of this card and what is common to all
(cd "$rocm/lib/rocblas/library"; find . -maxdepth 1 -type f \( -name '*gfx1100*' -o ! -name '*gfx*' \) -exec cp -u -t "$out/lib/rocblas/library" {} +)
(cd "$rocm/lib/hipblaslt/library"; find . -maxdepth 1 -type f ! -name '*gfx*' -exec cp -u -t "$out/lib/hipblaslt/library" {} +
 if [ -d gfx1100 ]; then cp -ru gfx1100 "$out/lib/hipblaslt/library/"; else find . -maxdepth 1 -name '*gfx1100*' -exec cp -u -t "$out/lib/hipblaslt/library" {} +; fi)
for l in hip hipblas hipblaslt rocblas rocsolver hsa-rocr amd_comgr rocprofiler-register; do
  for f in "$rocm/share/doc/$l"/LICENSE*; do [ ! -f "$f" ] || { mkdir -p "$out/lib/licences"; cp -L "$f" "$out/lib/licences/$l-$(basename "$f")"; }; done; done
for s in card.sh serve-qwen4-auto.sh serve-auto.sh serve-256k.sh serve-glimmer.sh serve-glimmer-radeon.sh; do cp "$root/scripts/$s" "$out/scripts/"; done
cp "$root/assets/qwen4-experts.bin" "$root/assets/hotlist.txt" "$out/assets/"; ln -sf bin/ds4-server "$out/ds4-server"      # where the launchers look for it
cp -Lru "$glimmer"/ref/* "$out/ref/glimmer/"
cp "$here/essai.sh" "$here/LISEZMOI.txt" "$out/"; chmod 755 "$out/essai.sh"
cp "$forced" "$out/ref/force.txt"; cp "$probs" "$out/ref/nvidia24.probs"
python3 "$here/textes.py" "$out" "$@" "$glimmer/requetes"
echo "$commit" > "$out/COMMIT"
# every library is in the directory, none comes from the system
missing=0
for p in "$out"/prog/*; do
  "$out/lib/ld-linux-x86-64.so.2" --library-path "$out/lib" --list "$p" | awk -v d="$out/lib/" -v p="$p" '/=>/ && index($3, d) != 1 {print p ": " $0; bad=1} END{exit bad}' || missing=1
done
[ "$missing" = 0 ] || { echo "libraries missing" >&2; exit 1; }
if grep -lr "/home/\|noreply@" "$out/prog" "$out/bin" "$out/scripts" "$out/essai.sh" "$out/LISEZMOI.txt" "$out"/ref/*.* "$out/textes" "$out/requetes" "$out/assets"; then echo "a path of the builder is in these files" >&2; exit 1; fi
if find "$out" -name '*.c' -o -name '*.cu' -o -name '*.cuh' -o -name '*.cpp' -o -name '*.h' -o -name '*.inc' | grep .; then echo "no source here" >&2; exit 1; fi
(cd "$out"; find . -type f ! -name SOMMES -print0 | sort -z | xargs -0 sha256sum > SOMMES)
du -sh "$out"
