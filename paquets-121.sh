#!/bin/bash
# What the packages of 1.2.1 have beside ds4-server, which is compiled elsewhere.
#   paquets-121.sh LINUX_FOLDER WINDOWS_FOLDER   adds ortariacore, the list of the models and the instructions; before the archives are made
#   paquets-121.sh ARCHIVES_FOLDER               writes install.sh, install.ps1 and SHA256SUMS there, with the version and the sums
#   VERSION=1.2.1  TAG=moteur-1.2.1              the release that they are for
# Needs gcc with the static C library, and mingw-w64.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
version=${VERSION:-1.2.1} tag=${TAG:-moteur-${VERSION:-1.2.1}}
linux=ortaria-moteur-linux-nvidia-x64.tar.gz windows=ortaria-moteur-windows-nvidia-x64.zip
case $# in
2)
    [ -f "$1/ds4-server" ] || { echo "no ds4-server in $1" >&2; exit 1; }
    [ -f "$2/ds4-server.exe" ] || { echo "no ds4-server.exe in $2" >&2; exit 1; }
    flags=(-std=gnu11 -O2 -s -static -DVERSION="\"$version\"" -ffile-prefix-map="$here"=.)
    gcc "${flags[@]}" -o "$1/ortariacore" "$here/os/ortariacore.c"
    x86_64-w64-mingw32-gcc "${flags[@]}" -o "$2/ortariacore.exe" "$here/os/ortariacore.c"
    for d in "$1" "$2"; do mkdir -p "$d/assets"; cp "$here/os/models.txt" "$d/assets/"; done
    cp "$here/os/README-linux.txt" "$1/README.txt"
    cp "$here/os/windows/LISEZMOI.txt" "$2/"
    rm -f "$2/ortaria.exe"        # its name is the one of the application, and ortariacore.exe does all that it did
    chmod 755 "$1/ds4-server" "$1/ortariacore" ;;
1)
    cd "$1"
    a=$(sha256sum $linux | cut -d' ' -f1) b=$(sha256sum $windows | cut -d' ' -f1)
    [ ${#a} = 64 ] && [ ${#b} = 64 ] || { echo "the two archives are not in $1" >&2; exit 1; }
    for f in install.sh install.ps1; do
        sed -e "s/@VERSION@/$version/g" -e "s/@TAG@/$tag/g" -e "s/@SUM_LINUX@/$a/g" -e "s/@SUM_WINDOWS@/$b/g" "$here/os/$f" > $f
        if grep -n '@[A-Z_]*@' $f; then exit 1; fi
    done
    cp "$here/os/install-app.sh" "$here/os/install-app.ps1" .
    sha256sum $linux $windows install.sh install.ps1 install-app.sh install-app.ps1 > SHA256SUMS ;;
*) sed -n '2,5p' "$0" >&2; exit 1 ;;
esac
