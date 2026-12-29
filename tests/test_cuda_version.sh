#!/bin/sh
# The build refuses a CUDA older than 13 with a clear message, before any compilation.  Compiles nothing.
cd "$(dirname "$0")/.." || exit 1
dir=$(mktemp -d) || exit 1
trap 'rm -r "$dir"' EXIT
bad=0
say() { if [ "$1" = 0 ]; then echo "ok   $2"; else echo "BAD  $2"; bad=1; fi; }
# a toolkit that only knows its version
fake() {
    mkdir -p "$dir/$1/bin"
    printf '#!/bin/sh\necho "nvcc: NVIDIA (R) Cuda compiler driver"\necho "Cuda compilation tools, release %s, V%s.93"\n' "$1" "$1" > "$dir/$1/bin/nvcc"
    chmod +x "$dir/$1/bin/nvcc"
}
run() { v=$1; shift; make -n "$@" CUDA_HOME="$dir/$v" > "$dir/out" 2>&1; }
for v in 11.8 12.4 12.8 13.0 13.3 14.0; do fake $v; done
for v in 11.8 12.4 12.8; do
    run $v ds4-server CUDA_ARCH=sm_86; r=$?
    [ $r != 0 ] && grep -q "CUDA 13 or later is needed" "$dir/out" && ! grep -q -e ' -c ' "$dir/out"; say $? "$v refused at once"
    run $v -B ds4_cuda.o; r=$?     # without CUDA_ARCH: before the first nvcc command
    [ $r != 0 ] && grep -q "CUDA 13 or later is needed" "$dir/out"; say $? "$v refused without CUDA_ARCH"
    run $v cpu; say $? "$v does not stop the CPU build"
done
for v in 13.0 13.3 14.0; do run $v ds4-server CUDA_ARCH=sm_86; say $? "$v accepted"; done
# the same in the code, for the builds that do not go through this Makefile
c() { ${CC:-cc} -E -x c++ -DCUDART_VERSION=$1 cuda/version.h > /dev/null 2> "$dir/out"; }
c 12080; r=$?; [ $r != 0 ] && grep -q "CUDA 13 or later is needed" "$dir/out"; say $? "code: 12.8 refused"
c 13000; say $? "code: 13.0 accepted"
exit $bad
