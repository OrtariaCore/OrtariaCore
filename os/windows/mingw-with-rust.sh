#!/bin/bash
# Links the programs for Windows with the lld that comes with Rust. The ld of binutils 2.40 writes wrong relocations for the
# thread-local storage of recent Rust: the programs then stop at once with 0xC0000005 on a real Windows.
# The gcc of Debian has the path of its ld written in it and ignores -fuse-ld: it only says here what it would run, and lld runs it.
set -euo pipefail
lld=$(rustc --print sysroot)/lib/rustlib/x86_64-unknown-linux-gnu/bin/gcc-ld/ld.lld
line=$(LC_ALL=C x86_64-w64-mingw32-gcc -fno-use-linker-plugin "$@" '-###' 2>&1 | grep -E '^ *"?[^ ]*/collect2' | tail -1)
[ -n "$line" ] || { echo "mingw-with-rust.sh: gcc did not say how it links" >&2; x86_64-w64-mingw32-gcc "$@" '-###' >&2; exit 1; }
eval "set -- $line"
shift
exec "$lld" "$@"
