#!/bin/bash
# What the packages have beside ds4-server, which is compiled elsewhere (Linux: make cuda-rtx; Windows: .github/workflows/windows.yml).
#   paquets.sh LINUX_FOLDER WINDOWS_FOLDER   adds ortariacore, the list of the models, the instructions and the licences; before the archives are made.
#                                            "-" in the place of a folder: not that one
#   paquets.sh ARCHIVES_FOLDER               writes install.sh, install.ps1 and SHA256SUMS there, with the version and the sums
#   paquets.sh LINUX_FOLDER WINDOWS_FOLDER ARCHIVES_FOLDER      all of it: adds, makes the two archives, writes the installers
#                                            ONLY_ARCHIVES=1: what is beside ds4-server is already there
#   TAG=moteur-VERSION                       the release that they are for; VERSION is the one of cli/Cargo.toml
#   ORTARIACORE_TARGET=folder                where cargo works (cli/target)
# Needs cargo with the targets x86_64-unknown-linux-gnu and x86_64-pc-windows-gnu, gcc with the static C library, mingw-w64 and python3.
set -euo pipefail
command -v cargo > /dev/null || PATH=$HOME/.cargo/bin:$PATH
here=$(cd "$(dirname "$0")" && pwd)
version=$(sed -n 's/^version = "\(.*\)"$/\1/p' "$here/cli/Cargo.toml" | head -n 1)
[ "${VERSION:-$version}" = "$version" ] || { echo "VERSION is $VERSION, cli/Cargo.toml says $version" >&2; exit 1; }
tag=${TAG:-moteur-$version}
linux=ortaria-moteur-linux-nvidia-x64.tar.gz windows=ortaria-moteur-windows-nvidia-x64.zip

# The ld of mingw writes wrong relocations: the program then crashes on a real Windows, and not under Wine.
export CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER=$here/os/windows/mingw-with-rust.sh

build() {      # target, what rustc gets beside: nothing of this computer stays in the program
    RUSTFLAGS="--remap-path-prefix=$here=. --remap-path-prefix=${CARGO_HOME:-$HOME/.cargo}=cargo --remap-path-prefix=$(rustc --print sysroot)=rust $2" \
        cargo build --manifest-path "$here/cli/Cargo.toml" --locked --release --target "$1" --target-dir "$target"
}
add() {        # folder, program, instructions
    install -m 755 "$2" "$1/"
    mkdir -p "$1/assets"; cp "$here/os/models.txt" "$1/assets/"
    cp "$3" "$1/$4"
    { echo "OrtariaCore $version: what the program ortariacore is made with"; echo; cat "$here/LICENSE"; python3 -I "$here/cli/licenses.py" texts; } > "$1/LICENSES.txt"
    if grep -qaF -e "$HOME/" -e "$here/" "$1/$(basename "$2")"; then echo "a path of this computer is in $2" >&2; exit 1; fi
}
programs() {
    target=${ORTARIACORE_TARGET:-$here/cli/target}
    [ "$1" = - ] || [ -f "$1/ds4-server" ] || { echo "no ds4-server in $1" >&2; exit 1; }
    [ "$2" = - ] || [ -f "$2/ds4-server.exe" ] || { echo "no ds4-server.exe in $2" >&2; exit 1; }
    if [ "$1" != - ]; then
        build x86_64-unknown-linux-gnu "-C target-feature=+crt-static"      # no library of the system: it starts on every Linux
        add "$1" "$target/x86_64-unknown-linux-gnu/release/ortariacore" "$here/os/README-linux.txt" README.txt
        chmod 755 "$1/ds4-server"
    fi
    if [ "$2" != - ]; then
        build x86_64-pc-windows-gnu "-C target-feature=+crt-static"
        python3 -I "$here/os/windows/relocations.py" "$target/x86_64-pc-windows-gnu/release/ortariacore.exe"
        add "$2" "$target/x86_64-pc-windows-gnu/release/ortariacore.exe" "$here/os/windows/LISEZMOI.txt" LISEZMOI.txt
        rm -f "$2/ortaria.exe"        # its name is the one of the application, and ortariacore.exe does all that it did
    fi
}
archives() {   # the folder in them is always ortaria-moteur; nothing says who made them, nor when
    mkdir -p "$3"
    python3 -I - "$1" "$3/$linux" "$2" "$3/$windows" <<'P'
import gzip, os, shutil, sys, tarfile, zipfile
def files(top): return sorted(os.path.relpath(os.path.join(d, f), top) for d, _, l in os.walk(top) for f in l)
lin, tgz, win, zipped = sys.argv[1:]
if lin != "-":
    def plain(i): i.uid = i.gid = 0; i.uname = i.gname = ""; i.mtime = 0; i.mode = 0o755 if i.mode & 0o100 else 0o644; return i
    with open(tgz, "wb") as out, gzip.GzipFile("", "wb", 6, out, 0) as z, tarfile.open(fileobj=z, mode="w", format=tarfile.GNU_FORMAT) as t:
        for f in files(lin): t.add(os.path.join(lin, f), "ortaria-moteur/" + f, filter=plain)
if win != "-":
    with zipfile.ZipFile(zipped, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f in files(win):
            i = zipfile.ZipInfo("ortaria-moteur/" + f.replace(os.sep, "/"), (2026, 1, 1, 0, 0, 0)); i.compress_type = zipfile.ZIP_DEFLATED; i.external_attr = 0o100644 << 16
            with open(os.path.join(win, f), "rb") as a, z.open(i, "w", force_zip64=True) as b: shutil.copyfileobj(a, b, 1 << 20)
P
}
installers() (
    cd "$1"
    [ -f $linux ] && [ -f $windows ] || { echo "the two archives are not in $1" >&2; exit 1; }
    a=$(sha256sum $linux | cut -d' ' -f1) b=$(sha256sum $windows | cut -d' ' -f1)
    for f in install.sh install.ps1; do
        sed -e "s/@VERSION@/$version/g" -e "s/@TAG@/$tag/g" -e "s/@SUM_LINUX@/$a/g" -e "s/@SUM_WINDOWS@/$b/g" "$here/os/$f" > $f
        if grep -n '@[A-Z_]*@' $f; then exit 1; fi
    done
    cp "$here/os/install-app.sh" "$here/os/install-app.ps1" .
    sha256sum $linux $windows install.sh install.ps1 install-app.sh install-app.ps1 > SHA256SUMS
)
case $# in
3) [ -n "${ONLY_ARCHIVES:-}" ] || programs "$1" "$2"; archives "$@"; if [ "$1" != - ] && [ "$2" != - ]; then installers "$3"; fi ;;
2) programs "$1" "$2" ;;
1) installers "$1" ;;
*) sed -n '2,12p' "$0" >&2; exit 1 ;;
esac
