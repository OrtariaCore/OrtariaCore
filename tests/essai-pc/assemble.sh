#!/usr/bin/env bash
# Puts the trial of a Windows PC together: the sources of a commit, the script, questions, texts, reference.
#   assemble.sh OUT COMMIT MODEL      MODEL: the folder of the trial of the RX 7900 (requetes, textes, ref/force.txt, ref/nvidia24.probs)
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"; root="$(cd "$here/../.." && pwd)"; out="$1" commit="$(git -C "$root" rev-parse "$2")" from="$3"
[ ! -e "$out" ] || { echo "$out is already there" >&2; exit 1; }
mkdir -p "$out/ref" "$out/requetes/qwen4" "$out/textes"
# only what the build and its notes need: no weight, no bench, no result of older trials
git -C "$root" archive --format=zip -9 -o "$out/ortaria-source.zip" "$commit" -- '*.c' '*.h' '*.inc' '*.cu' '*.cuh' '*.cpp' os assets/hotlist.txt assets/qwen4-experts.bin LICENSE Makefile
cp "$from/ref/force.txt" "$from/ref/nvidia24.probs" "$out/ref/"
cp -r "$from/requetes/nemochonk" "$from/requetes/glimmer" "$out/requetes/"
for t in texte1 texte2 code1 code2 doc7K doc15K; do cp "$from/textes/$t.txt" "$out/textes/"; done
# Qwen4 gets the questions of Glimmer, without reflection, always the same words
python3 - "$out/requetes" <<'P'
import json, pathlib, sys
top = pathlib.Path(sys.argv[1])
for f in sorted((top / "glimmer").glob("*.json")):
    if f.stem == "image": continue
    q = json.loads(f.read_text(encoding="utf-8")) | {"model": "qwen4", "temperature": 0, "reasoning_effort": "none"}
    (top / "qwen4" / f.name).write_text(json.dumps(q), encoding="utf-8")
P
cp "$here/essai.ps1" "$here/LISEZMOI.txt" "$root/os/windows/INSTALLER.txt" "$out/"; sed -i 's/\r*$/\r/' "$out/LISEZMOI.txt"
echo "$commit" > "$out/VERSION"
if grep -rlI "/home/\|noreply@" "$out"; then echo "a path of the builder is in these files" >&2; exit 1; fi
(cd "$out" && find . -type f ! -name SOMMES -print0 | sort -z | xargs -0 sha256sum > SOMMES); du -sh "$out"
