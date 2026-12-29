#!/bin/bash
# Functions of the card as stubs, to link the Windows programs with no card: windows_stubs.sh CC OUT.obj OBJECTS...   (os/windows/CMakeLists.txt, TRIAL)
cc="$1" out="$2"; shift 2
nm="${cc%gcc*}nm"; command -v "$nm" > /dev/null || nm=x86_64-w64-mingw32-nm
"$nm" "$@" | awk '$1 == "U" {u[$2]} $2 ~ /^[TDBRC]$/ {d[$3]} END {for (x in u) if (!(x in d) && x ~ /^g_/) print "long long " x "[64];"; for (x in u) if (!(x in d) && x ~ /^(ds4_gpu|qx_|qd_|m5iq|glm_|gl_|ds4_glimmer_gpu|ds4_ggml|ds4_mmq|ds4_repack|cuda)/) print "long long " x "(void) {return 0;}"}' | sort > "$out.c"
exec "$cc" -c -fno-builtin -o "$out" "$out.c"
