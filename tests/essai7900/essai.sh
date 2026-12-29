#!/usr/bin/env bash
# Premier essai d'OrtariaCore sur une vraie RX 7900 XTX ou XT : Qwen4, NemoChonk et Glimmer, dans cet ordre.
#   ./essai.sh DOSSIER_POIDS SORTIE
# DOSSIER_POIDS : les fichiers dont LISEZMOI.txt donne les noms ; un modèle dont les poids manquent est sauté.
# SORTIE        : tout y est gardé.  On relance la même commande après une coupure : une étape réussie n'est pas refaite si la commande et
#                 les réglages sont les mêmes.  Avec d'autres programmes ou une autre carte, l'ancien essai est rangé dans SORTIE/avant-N.
#
# L'ordre : carte, mémoire et bus, justesse des noyaux puis des trois modèles, vitesses, l'essentiel des trois modèles, comparaisons.
#
#   DUREE=3600             secondes en tout pour ce lancement ; l'essentiel des trois modèles passe d'abord, les comparaisons ensuite
#   MODELES="qwen4 nemochonk glimmer"   les modèles à essayer
#   SUITE=0                l'essentiel seulement, sans les comparaisons
#   REFAIRE="nom nom"      étapes à refaire même si elles ont réussi
#   VERSIONS="24 16 12"    versions de Glimmer ; sinon la plus grande qui tient dans la carte, les autres dans la suite
#   HIP_VISIBLE_DEVICES=n  la carte, s'il y en a plusieurs
#
# Un calcul faux arrête l'essai.  Un écart un peu au-dessus de sa limite est écrit dans le bilan, « à regarder », et n'arrête rien.
# Un autre échec, ou une étape trop longue, n'arrête pas la suite.
# Seuils : noyaux à 50 % au moins du débit de lecture mesuré, diagnostic sous 35 % ; Qwen4 à 120 tok/s en texte avec brouillon ;
# un réglage est gardé si le gain médian est d'au moins 3 % dans les deux sens.
# Ni la puissance ni les fréquences ne sont touchées : elles sont lues.
set -u
export LC_ALL=C
ICI="$(cd "$(dirname "$0")" && pwd)"
[ $# -eq 2 ] || { sed -n '2,20p' "$0"; exit 64; }
POIDS="$(cd "$1" 2>/dev/null && pwd)" || { echo "dossier des poids introuvable : $1" >&2; exit 64; }
mkdir -p "$2/tmp" "$2/reponses" && S="$(cd "$2" && pwd)" || exit 64
exec 9>> "$S/verrou"; flock -n 9 || { echo "un essai écrit déjà dans $S" >&2; exit 75; }
DUREE="${DUREE:-3600}"; MODELES=" ${MODELES:-qwen4 nemochonk glimmer} "; SECONDS=0; FAUX=; LU=0
dit() { echo "$(date +%T) $*" | tee -a "$S/journal.txt"; }
reste() { echo $((DUREE - SECONDS)); }
rc() { cat "$S/$1.rc" 2>/dev/null; }
a_voir() { local m="$1 : $2"; grep -qxF -- "$m" "$S/a-regarder.txt" 2>/dev/null || { echo "$m" >> "$S/a-regarder.txt"; dit "À REGARDER, $m"; }; }
veut() { [[ "$MODELES" == *" $1 "* ]]; }

# ---- la carte, les programmes ----
. "$ICI/scripts/card.sh"
CARTE="$(amd_pick)"; [ -n "$CARTE" ] && [ -z "${HIP_VISIBLE_DEVICES:-}${ROCR_VISIBLE_DEVICES:-}" ] && export HIP_VISIBLE_DEVICES="${CARTE%% *}"
# ESSAI_LIBS_AVANT, ESSAI_SANS_ARRET, ESSAI_DEJA (étapes tenues pour faites) : pour vérifier ce script sans carte, rien d'autre
export AMD_LOG_LEVEL="${AMD_LOG_LEVEL:-1}" GPU_MAX_HW_QUEUES="${GPU_MAX_HW_QUEUES:-8}" TMPDIR="$S/tmp" DS4_LOCK_FILE="$S/tmp/ds4.lock" DS4_CUDA_NO_Q8_F16_CACHE=1
unset LD_LIBRARY_PATH LD_PRELOAD
export ICI POIDS S

# Ce que l'étape va faire : la commande et les réglages qui comptent.  Les programmes et la carte : voir identite.
cle() { printf '%s\n' "$@"; env | grep '^DS4_\|^GPU_\|^HSA_\|^HIP_VISIBLE\|^ROCR_VISIBLE' | sort; }
range() {     # NOM : le journal d'avant est gardé sous un numéro, ce que l'étape avait laissé s'en va, et ce qui en dépend est à refaire
  local n="$1" k=1 f
  if [ -f "$S/$n.log" ]; then while [ -e "$S/$n.log.$k" ]; do k=$((k + 1)); done; mv "$S/$n.log" "$S/$n.log.$k"; fi
  rm -f "${S:?}/${n:?}.rc" "${S:?}/${n:?}.cle" "${S:?}/${n:?}.probs" "${S:?}/${n:?}-compare.rc" "${S:?}/${n:?}-compare.cle"
  for f in "$S/a-regarder.txt" "$S/juges.txt"; do [ ! -f "$f" ] || sed -i "/^$n /d" "$f"; done
}
# etape NOM LIMITE [VAR=valeur ...] COMMANDE... : une fois, avec une limite ; journal dans NOM.log, code de fin dans NOM.rc, commande dans NOM.cle
etape() {
  local n="$1" l="$2" r t c; shift 2
  if [[ " ${ESSAI_DEJA:-} " == *" $n "* ]]; then dit "$n : sauté, répétition sans carte"; return 0; fi
  if [ "$(rc "$n")" = 0 ] && [[ " ${REFAIRE:-} " != *" $n "* ]]; then
    if [ "$(cle "$@")" = "$(cat "$S/$n.cle" 2>/dev/null)" ]; then dit "$n : déjà fait"; return 0; fi
    dit "$n : à refaire, la commande ou les réglages ont changé"
  fi
  range "$n"
  r=$(reste); if [ "$r" -lt 15 ]; then dit "$n : PAS FAIT, plus de temps"; return 99; fi
  [ "$l" -le "$r" ] || l=$r
  echo encours > "$S/$n.rc"; cle "$@" > "$S/$n.cle"; dit "$n : commence (limite $l s)"; t=$SECONDS; echo "$n debut $(date +%s)" >> "$S/heures.txt"
  timeout -k 10 "$l" env "$@" > "$S/$n.log" 2>&1 9>&-; c=$?
  echo $c > "$S/$n.rc"; echo "$n fin $(date +%s)" >> "$S/heures.txt"
  case $c in
  0) dit "$n : fini en $((SECONDS - t)) s" ;;
  124|137) dit "$n : TROP LONG, coupé après $((SECONDS - t)) s" ;;
  *) dit "$n : ÉCHEC, code $c, en $((SECONDS - t)) s : $(grep -v '^$' "$S/$n.log" | tail -n 1 | cut -c1-160)" ;;
  esac
  return $c
}
# Des résultats d'autres programmes ou d'une autre carte ne se mélangent pas à ceux-ci : ils sont rangés à part.
identite() {
  local k=1 f; { cat "$ICI/COMMIT"; cksum < "$ICI/essai.sh"; grep "^CARD" "$S/carte.log" | sed 's/, [0-9]* MiB left//'; } > "$S/tmp/identite" 2>/dev/null
  if cmp -s "$S/tmp/identite" "$S/identite"; then return 0; fi
  if ls "$S"/*.rc 2>/dev/null | grep -qv '/\(machine\|carte\)\.rc$'; then
    while [ -e "$S/avant-$k" ]; do k=$((k + 1)); done; mkdir "$S/avant-$k"
    for f in "$S"/*; do case "${f##*/}" in avant-*|tmp|verrou|journal.txt|machine.*|carte.log|carte.rc|carte.cle|heures.txt|carte.csv) ;; *) mv "$f" "$S/avant-$k/" ;; esac; done
    mkdir -p "$S/reponses"; dit "autre carte ou autres programmes que la dernière fois : ces résultats-là sont dans $S/avant-$k, tout est refait"
  fi
  mv "$S/tmp/identite" "$S/identite"
}
# un programme du dossier : lance NOM LIMITE "VAR=.. VAR=.." PROGRAMME ARGUMENTS...
lance() { local n="$1" l="$2" v="$3" p="$4"; shift 4; etape "$n" "$l" $v "$ICI/bin/$p" "$@"; }
faux() {
  FAUX="$1"; dit "CALCUL FAUX : $1"
  [ -n "${ESSAI_SANS_ARRET:-}" ] || { dit "arrêt ; tout est dans $S"; exit 2; }
}
juste() {     # les programmes d'essai finissent par 2, ou écrivent FAILED ou WRONG, quand un résultat est faux
  if [ "$(rc "$1")" = 2 ] || grep -q "FAILED\|WRONG" "$S/$1.log" 2>/dev/null; then faux "$1 : $(grep -m 1 "FAILED\|WRONG" "$S/$1.log" | cut -c1-160)"; fi
}
taille() { [ "$(stat -Lc %s "$POIDS/$1" 2>/dev/null || echo 0)" = "$2" ] || { dit "poids absents ou incomplets : $1 ($2 octets attendus)"; return 1; }; }

# Ce qui est faux, et ce qui dépasse seulement sa limite : une fonction par programme dont le code de fin ne le dit pas.  Rien d'écrit : rien de faux.
# test_m5_half : des bits qui devaient être les mêmes, une colonne qui dépend des autres, un résultat qui n'est pas un nombre (1e+09) ou à plus de 10 %
bits_faux() { awk '/A COLUMN DEPENDS/ || /^deep .*FAILED/ {print; exit} / gap .*FAILED/ {g = $0; sub(/.* gap /, "", g); sub(/[ ,].*/, "", g); if (g ~ /nan|inf/ || g + 0 > 0.1) {print; exit}}' "$S/$1.log" 2>/dev/null; }
bits_ecart() { grep " gap .*FAILED" "$S/$1.log" 2>/dev/null; }
# glimmer-amd-pass : « FAIL: ... » est une comparaison exacte ; « FAIL nom ... off by x » est à regarder, sauf pas un nombre ou plus de 10 %
passe_fausse() { awk '/^FAIL: / {print; exit} /^FAIL .*off by/ {x = $0; sub(/.*off by /, "", x); sub(/,.*/, "", x); if (x ~ /nan|inf/ || x + 0 > 0.1) {print; exit}}' "$S/$1.log" 2>/dev/null; }
# test_qwen4_draft : la valeur est l'avant-dernier mot.  Le graphe du brouillon ne sert que dans la comparaison de hipGraph.
brouillon_faux() { awk '/FAILED$/ && NF > 2 && !/graph/ {v = $(NF - 1); if (v ~ /nan|inf/ || /bits of|best of a row/ || (/^BF16/ && (v + 0 > 0.1 || v + 0 == 0)) || (/cosine/ && v + 0 < 0.9) || (/^proposals/ && v + 0 < 4)) {print; exit}}' "$S/$1.log" 2>/dev/null; }
brouillon_graphe() { grep "graph.*FAILED$" "$S/$1.log" 2>/dev/null; }

mediane() { sort -g | awk '{v[NR]=$1} END {if (!NR) {print "-"; exit} print NR%2 ? v[(NR+1)/2] : (v[NR/2]+v[NR/2+1])/2}'; }
# Qwen4 : « text 1 T=0 presence 0.0: 200 tokens, ..., 41.2 and 121.4 tok/s ok » : texte, T, sans, avec.  La vitesse d'un texte
# DIFFERENT de celui sans brouillon, ou trop court, ne compte nulle part.
vitesses() { cat "$@" 2>/dev/null | sed -n 's/^text \([0-9]*\) T=\([0-9]\).* \([0-9.]*\) and \([0-9.]*\) tok\/s ok$/\1 \2 \3 \4/p'; }
ecartes() { cat "$@" 2>/dev/null | grep "^text .* tok/s " | grep -vc " ok$"; }
paires_qwen() { awk 'NR == FNR {if ($4 > 0) was[$1, $2] = $4; next} ($1, $2) in was {printf "%.4f\n", $4/was[$1, $2]}' <(vitesses "$S/$1.log") <(vitesses "$S/$2.log"); }
# NemoChonk : le journal du serveur donne pour chaque demande : nom, jetons lus, secondes de lecture, jetons écrits, tok/s
demandes() {
  awk '/^demande /{d = $2} /prompt done/{split($0, a, "ctx="); split(a[2], b, /[: ]/); c = b[2]; p = $NF + 0} / gen=[0-9]+.* finish=/{split($0, a, " gen="); g = a[2] + 0; t = $NF - p; if (d != "" && t > 0 && !/error=/) printf "%s %d %.3f %d %.2f\n", d, c, p, g, g/t; d = ""}' "$S/$1.log" 2>/dev/null
}
nemo_v() { demandes "$1" | awk -v m="$2" '$1 ~ m && $4 >= 32 {print $5}' | mediane; }
# Glimmer : les nombres sont dans la réponse
champ() { echo "$(sed -n "s/.*\"$2\":\([0-9.]*\).*/\1/p" "$1" 2>/dev/null | tail -n 1)"; }
vitesse() { local f; for f in "$S/reponses/$1"-$2*.json; do [ -s "$f" ] && champ "$f" predicted_per_second; done | mediane; }
lecture() {                                                                              # jetons lus par seconde, le début gardé en cache ôté
  local f; for f in "$S/reponses/$1"-$2*.json; do [ -s "$f" ] || continue
    echo "$(champ "$f" prompt_tokens) $(champ "$f" cached_tokens) $(champ "$f" prompt_ms)" | awk '$3 > 0 {printf "%.1f\n", ($1 - $2)*1000/$3}'; done | mediane
}
texte_de() { grep -o '"\(reasoning_\)\?content":"\([^"\\]\|\\.\)*' "$1" 2>/dev/null; }
differents() {                                                                           # réponses dont les textes ne sont pas les mêmes, de $1 à $2
  local f b n=0; for f in "$S/reponses/$1"-*.json; do b="$S/reponses/$2-${f#"$S/reponses/$1-"}"; [ -s "$f" ] && [ -s "$b" ] || continue
    [ "$(texte_de "$f")" = "$(texte_de "$b")" ] || n=$((n + 1)); done; echo $n
}
paires() {                                                                               # rapports, demande par demande : $2 devant $1 ; MEMES=1 : si le texte est le même
  local f a b champ_="${3:-predicted_per_second}"
  for f in "$S/reponses/$1"-*.json; do
    b="$S/reponses/$2-${f#"$S/reponses/$1-"}"; [ -s "$f" ] && [ -s "$b" ] || continue
    [ -z "${MEMES:-}" ] || [ "$(texte_de "$f")" = "$(texte_de "$b")" ] || continue
    a=$(champ "$f" "$champ_"); b=$(champ "$b" "$champ_"); awk -v a="${a:-0}" -v b="${b:-0}" 'BEGIN {if (a > 0 && b > 0) printf "%.4f\n", b/a}'
  done
}
plus_haut() {                                                                            # mémoire de la carte la plus haute pendant une étape, en Mio
  local a b; a=$(awk -v n="$1" '$1 == n && $2 == "debut" {x = $3} END {print x}' "$S/heures.txt" 2>/dev/null); b=$(awk -v n="$1" '$1 == n && $2 == "fin" {x = $3} END {print x}' "$S/heures.txt" 2>/dev/null)
  [ -n "$a" ] && [ -n "$b" ] && [ "$b" -ge "$a" ] && awk -F, -v a="$a" -v b="$b" '$1 + 0 >= a && $1 + 0 <= b {n++; if ($4 + 0 > m) m = $4 + 0} END {if (n) print m; else print "-"}' "$S/carte.csv" 2>/dev/null || echo -
}
# NOM, gain, gain du premier tour, du second, paires, textes différents
verdict() { awk -v n="$1" -v g="$2" -v a="$3" -v b="$4" -v k="$5" -v d="${6:-0}" 'BEGIN {if (a == "-" || b == "-") {if (d > 0) printf "%s : PAS GARDÉ, %d textes différents\n", n, d; exit}
  printf "%s : médiane %+.1f %% sur %d paires (premier tour %+.1f, second %+.1f), seuil +3 %% et les deux tours positifs : %s\n", n, 100*(g-1), k, 100*(a-1), 100*(b-1), (d > 0 ? "PAS GARDÉ, " d " textes différents, non comptés : à regarder" : (g >= 1.03 && a > 1 && b > 1) ? "GARDÉ" : "PAS GARDÉ")}'; }
gain() {
  local a b d MEMES=1; a=$(paires "$2-1" "$3-1"); b=$(paires "$2-2" "$3-2"); d=$(( $(differents "$2-1" "$3-1") + $(differents "$2-2" "$3-2") ))
  verdict "$1" "$(printf '%s\n' $a $b | grep . | mediane)" "$(printf '%s\n' $a | grep . | mediane)" "$(printf '%s\n' $b | grep . | mediane)" "$(printf '%s\n' $a $b | grep -c .)" "$d"
}
bilan() {
  local f n a b t v l
  {
    echo "OrtariaCore sur Radeon, essai du $(date '+%F %T'), programmes $(cat "$ICI/COMMIT" 2>/dev/null)"
    grep -h "^CARD\|^clock" "$S/carte.log"
    [ -z "$FAUX" ] || echo "CALCUL FAUX : $FAUX"
    [ ! -s "$S/a-regarder.txt" ] || { echo; echo "== à regarder"; cat "$S/a-regarder.txt"; }
    echo; echo "== étapes (0 : réussie, 124 : trop longue)"
    for f in $(ls -tr "$S" | grep '\.rc$'); do printf '%-22s %s\n' "${f%.rc}" "$(cat "$S/$f")"; done
    echo; echo "== mémoire et bus"; grep -h "GBS\|GB/s\| us" "$S/memoire.log"
    echo; echo "== justesse"; grep -h "ok$\|FAILED" "$S"/{tuiles,poids,experts}.log
    for n in formats lecture-bits nemo-experts nemo-cles nemo-attention nemo-flux glimmer-noyaux brouillon; do [ ! -f "$S/$n.log" ] || echo "$n : $(tail -n 1 "$S/$n.log")"; done
    for f in "$S"/passe-*.log; do [ -f "$f" ] && echo "Glimmer, deux couches, $(basename "$f" .log) : $(grep "^PASS\|^FAIL" "$f" | tail -n 1)"; done
    [ ! -f "$S/logits-compare.log" ] || echo "Qwen4 contre la carte NVIDIA : $(tail -n 1 "$S/logits-compare.log")"
    cat "$S/juges.txt" "$S/cent.txt"
    echo; echo "== noyaux d'experts, Qwen4 et NemoChonk (seuil : 50 % de la lecture ; sous 35 % : diagnostic)"; grep -h "^BLOCK" "$S/blocs.log"; grep -h "^NEMO" "$S/nemo-blocs.log"
    [ ! -f "$S/blocs-lds.log" ] || { echo "-- tables dans la mémoire du bloc :"; grep -h "^BLOCK" "$S/blocs-lds.log"; }
    echo "réglage retenu pour Qwen4 : $(cat "$S/reglages.txt")"
    echo "-- Glimmer, meilleur bloc de chaque produit :"; cat "$S/meilleurs.txt"
    for v in 24 16 12; do [ -s "$S/reglage-$v.txt" ] && echo "réglage retenu pour Glimmer $v Go : $(cat "$S/reglage-$v.txt")"; done
    echo; echo "== lecture des documents, noyaux"; grep -h "^PROMPT" "$S"/{lots,lots-points}.log; grep -h "^ATTENTION\|^INDEX\|^attention.*\(ok\|FAILED\)$" "$S/attention.log"
    a=$(grep -h "^sum" "$S/lots.log"); b=$(grep -h "^sum" "$S/lots-points.log")
    if [ -n "$a" ] && [ -n "$b" ]; then [ "$a" = "$b" ] && echo "instructions matricielles et produits simples : mêmes bits" || echo "instructions matricielles et produits simples : BITS DIFFÉRENTS ($a / $b)"; fi

    echo; echo "== Qwen4, tok/s, médianes (texte : 1 et 2 ; code : 3 et 4)"
    for n in texte-1 graphes-1 graphes-2 texte-2; do
      [ ! -f "$S/$n.log" ] || printf '%-10s texte %s sans brouillon, %s avec ; code %s, %s\n' "$n" "$(vitesses "$S/$n.log" | awk '$1<3{print $3}' | mediane)" \
        "$(vitesses "$S/$n.log" | awk '$1<3{print $4}' | mediane)" "$(vitesses "$S/$n.log" | awk '$1>2{print $3}' | mediane)" "$(vitesses "$S/$n.log" | awk '$1>2{print $4}' | mediane)"
    done
    t=$(vitesses "$S/texte-1.log" "$S/texte-2.log" | awk '$1<3{print $4}' | mediane)
    [ "$t" = - ] || awk -v t="$t" 'BEGIN{printf "texte avec brouillon : %.1f tok/s, seuil 120 : %s\n", t, (t >= 120 ? "TENU" : "PAS TENU")}'
    l=$(ecartes "$S"/texte-?.log "$S"/graphes-?.log); [ "$l" = 0 ] || { echo "$l textes différents avec et sans brouillon, ou trop courts : leurs vitesses ne sont comptées nulle part"; grep -h "^text .*DIFFERENT" "$S"/texte-?.log "$S"/graphes-?.log | cut -c1-160 | sort | uniq -c | head -n 8; }
    for n in logits texte-1 documents qwen4-serveur; do [ ! -f "$S/$n.rc" ] || echo "carte, au plus haut pendant $n : $(plus_haut $n) Mio sur $MIO"; done
    a=$(paires_qwen texte-1 graphes-1); b=$(paires_qwen texte-2 graphes-2)
    [ ! -f "$S/graphes-1.log" ] || verdict "hipGraph" "$(printf '%s\n' $a $b | grep . | mediane)" "$(printf '%s\n' $a | grep . | mediane)" "$(printf '%s\n' $b | grep . | mediane)" "$(printf '%s\n' $a $b | grep -c .)" "$l"
    [ -z "$(brouillon_graphe brouillon)" ] || echo "hipGraph du brouillon FAUX, donc hipGraph PAS GARDÉ : $(brouillon_graphe brouillon | head -n 1)"
    grep -h "^read text" "$S/documents.log"
    if [ -f "$S/petite.log" ]; then
      echo "-- carte ramenée à 12 Go (experts en RAM)"; grep -h "packed: experts" "$S/petite.log"
      [ "$(rc petite)" != refusee ] || echo "REFUSÉE : la place prise n'a pas été vue par le programme, aucun expert n'a été lu en RAM ; ces vitesses ne sont pas celles d'une carte de 12 Go"; grep -h "on the card\|^text\|tok/s" "$S/petite.log" | cut -c1-200 | tail -n 8
      [ ! -f "$S/petite-compare.log" ] || tail -n 1 "$S/petite-compare.log"
    fi

    echo; echo "== NemoChonk IQ2_S, serveur, médianes (400 jetons au plus par réponse)"
    [ ! -f "$S/nemo-disque.log" ] || echo "disque : $(tail -n 1 "$S/nemo-disque.log")"
    [ ! -f "$S/nemo-1.log" ] || printf '%-10s %12s %12s %12s %12s %10s\n' "étape" "texte p=1" "texte p=0,95" "code p=1" "code p=0,95" "carte Mio"
    for n in nemo-1 nemo-2 nemo-16go; do [ -f "$S/$n.log" ] || continue
      printf '%-10s %12s %12s %12s %12s %10s\n' "$n" "$(nemo_v $n '^texte.*-1$')" "$(nemo_v $n '^texte.*-95$')" "$(nemo_v $n '^code.*-1$')" "$(nemo_v $n '^code.*-95$')" "$(plus_haut $n)"; done
    for n in nemo-1 nemo-2 nemo-16go; do [ -f "$S/$n.log" ] || continue
      demandes $n | awk -v n=$n '$1 ~ /^lire/ && $3 > 0 {printf "%s, %s : %d jetons lus en %.2f s, %.0f tok/s\n", n, $1, $2, $3, $2/$3}'
      grep -h "m5 copy profile\|m5 ssd profile\|m5 time profile" "$S/$n.log" | sed "s/^/$n, /"; done
    echo "(copies : les octets des experts divisés par tout le temps de lecture ou de réponse, donc moins que le débit du bus mesuré plus haut)"

    echo; echo "== Glimmer, serveur, médianes, top_p 0,95"
    printf '%-22s %9s %9s %11s %11s %11s %12s\n' "étape" "texte t/s" "code t/s" "lire 7K t/s" "lire 15K" "lire 30K" "carte Mio"
    for f in $(ls -tr "$S" | grep '^glimmer-[0-9].*\.rc$' | grep -v juste); do n="${f%.rc}"
      printf '%-22s %9s %9s %11s %11s %11s %12s\n' "$n" "$(vitesse "$n" texte)" "$(vitesse "$n" code)" "$(lecture "$n" lire7K)" "$(lecture "$n" lire15K)" "$(lecture "$n" lire30K)" "$(plus_haut "$n")"; done
    for v in 24 16 12; do
      gain "version $v, blocs réglés contre blocs de départ" "glimmer-$v-depart" "glimmer-$v-regle"
      gain "version $v, hipGraph" "glimmer-$v-regle" "glimmer-$v-graphe"
      [ ! -f "$S/glimmer-$v-sans.rc" ] || { l=$(paires "glimmer-$v-sans" "glimmer-$v-regle-1" | mediane); echo "version $v, brouillon : $l fois la vitesse sans brouillon (médiane)"; }
      [ ! -f "$S/glimmer-$v-points.rc" ] || { l=$(paires "glimmer-$v-points" "glimmer-$v-regle-1" prompt_ms | mediane); [ "$l" = - ] || awk -v v="$v" -v l="$l" 'BEGIN {printf "version %s, lecture : instructions matricielles %.2f fois plus rapides que les produits simples\n", v, 1/l}'; }
    done
  } > "$S/BILAN.txt" 2>/dev/null
}

# ---- ce qu'est la machine ----
machine() {
  uname -a; grep -m 1 "model name" /proc/cpuinfo; nproc; free -m; df -h "$S" "$POIDS"; id -nG; ls -l /dev/kfd /dev/dri; echo "cartes : rang, génération, Mio libres, Mio en tout, Mo/s du bus (0 : inconnu)"; amd_cards
  local d f
  for d in /sys/class/drm/card*/device; do
    [ "$(cat "$d/vendor" 2>/dev/null)" = 0x1002 ] || continue; echo "$d"
    for f in device current_link_speed current_link_width max_link_speed max_link_width mem_info_vram_total mem_info_vram_used mem_info_gtt_total pp_dpm_sclk pp_dpm_mclk power_dpm_force_performance_level vbios_version; do echo "  $f: $(cat "$d/$f" 2>/dev/null | tr '\n' ' ')"; done
  done
  cat /sys/module/amdgpu/version 2>/dev/null; ls -lL "$POIDS"; return 0
}
carte_drm() { # rang : le dossier du pilote pour cette carte, dans l'ordre de ROCm, comme amd_cards
  local top="${KFD_TOP:-/sys/class/kfd/kfd/topology/nodes}" dri="${DRI_TOP:-/sys/class/drm}" n r=0 g m
  for n in $(ls "$top" 2>/dev/null | sort -n); do
    g=$(awk '$1=="gfx_target_version"{print $2}' "$top/$n/properties" 2>/dev/null); [ -n "$g" ] && [ "$g" != 0 ] || continue
    if [ "$r" = "$1" ]; then m=$(awk '$1=="drm_render_minor"{print $2}' "$top/$n/properties"); [ ! -r "$dri/renderD$m/device/mem_info_vram_used" ] || echo "$dri/renderD$m/device"; return; fi
    r=$((r + 1))
  done
}
suivi() {     # la carte de l'essai seule ; si le pilote ne la montre pas, celles d'AMD qu'il montre
  local d l; l=$(carte_drm "${CARTE%% *}"); [ -n "$l" ] || l=$(ls -d /sys/class/drm/card*/device 2>/dev/null)
  while sleep 1; do for d in $l; do
    [ -r "$d/mem_info_vram_used" ] && [ "$(cat "$d/vendor" 2>/dev/null || echo 0x1002)" = 0x1002 ] || continue
    echo "$(date +%s),$(date +%T),$(basename "$(dirname "$d")"),$(( $(cat "$d/mem_info_vram_used") >> 20 )),$(cat "$d/gpu_busy_percent" 2>/dev/null),$(awk '/\*/{print $2}' "$d/pp_dpm_sclk" 2>/dev/null),$(awk '/\*/{print $2}' "$d/pp_dpm_mclk" 2>/dev/null),$(cat "$d"/hwmon/hwmon*/power1_average 2>/dev/null | head -n 1),$(cat "$d"/hwmon/hwmon*/temp2_input 2>/dev/null | head -n 1)"
  done; done >> "$S/carte.csv" 2>/dev/null
}
export -f machine amd_cards amd_pick amd_asked amd_bus amd_refusal
REFAIRE="${REFAIRE:-} machine carte"                   # toujours : c'est peut-être une autre machine
etape machine 20 bash -c machine
[ -s "$S/carte.csv" ] || echo "seconde,heure,carte,vram_mio,occupation,coeur,memoire,microwatts,milli_degres" > "$S/carte.csv"
suivi 9>&- & SUIVI=$!; BALLAST=
fin() { trap - EXIT; kill $SUIVI $BALLAST 2>/dev/null; bilan; }
trap fin EXIT; trap 'exit 130' INT TERM

lance carte 30 "" sonde card || { dit "la carte ne répond pas : voir carte.log et machine.log"; exit 1; }
grep -q "gfx1100" "$S/carte.log" || [ -n "${ESSAI_SANS_ARRET:-}" ] || { dit "ces programmes sont pour gfx1100 (RX 7900) : $(grep ^CARD "$S/carte.log")"; exit 1; }
MIO=$(sed -n 's/^CARD.* \([0-9]*\) MiB, .*/\1/p' "$S/carte.log"); MIO=${MIO:-0}
identite
# un conteneur peut cacher la description des cartes : la mémoire libre est alors celle que HIP a dite
[ -n "$CARTE" ] || export VRAM_FREE_MIB="${VRAM_FREE_MIB:-$(sed -n 's/^CARD.* \([0-9]*\) MiB left.*/\1/p' "$S/carte.log")}"

# ---- 1. mémoire et bus ----
lance memoire 100 "" sonde memory; juste memoire
LU=$(awk '/^READ_GBS/{print $2}' "$S/memoire.log" 2>/dev/null); LU=${LU:-0}; dit "lecture par les unités de calcul : $LU Go/s"

# ---- 2. justesse des noyaux, contre le processeur ----
lance tuiles 30 "" sonde tiles; juste tuiles
lance poids 60 "" sonde weights; juste poids
lance experts 60 "" sonde experts; juste experts
lance formats 150 "" test_m5_iq; juste formats
lance lots 60 "" sonde prompt; juste lots
lance attention 60 "" sonde attention; juste attention
lance lecture-bits 120 "" test_m5_half
if [ -n "$(bits_faux lecture-bits)" ]; then faux "lecture-bits : $(bits_faux lecture-bits | cut -c1-160)"; fi
while read -r l; do [ -z "$l" ] || a_voir lecture-bits "écart au-dessus de la limite : ${l:0:160}"; done <<< "$(bits_ecart lecture-bits)"
if veut nemochonk; then
  lance nemo-experts 60 "" sonde-nemo experts; juste nemo-experts
  lance nemo-cles 60 "" sonde-nemo keys; juste nemo-cles
  lance nemo-attention 60 "" sonde-nemo attention; juste nemo-attention
  lance nemo-flux 60 "" sonde-nemo streams; juste nemo-flux        # les experts en retard, avec de vrais flux, copies et événements
fi
# Glimmer, passes entières sur deux couches : la même chose que sur le processeur, puis avec chaque réglage qui sera mesuré
passe() {
  local n="$1" v="$2" l; shift 2; local d="$ICI/ref/glimmer/$v" b= i=; [ -s "$d/model.gguf" ] || { dit "passe-$n : PAS FAIT, il manque $d"; return; }
  [ ! -s "$d/draft.gguf" ] || b="$d/draft.gguf"
  [ ! -s "$d/vision.gguf" ] || i="$d/vision.gguf"
  etape "passe-$n" 120 "$@" "$ICI/bin/glimmer-amd-pass" "$d/model.gguf" "$b" "$i" "$S/tmp/passe-$n" "$d/reference" "$d/witness"
  if [ -n "$(passe_fausse "passe-$n")" ]; then faux "passe-$n : $(passe_fausse "passe-$n")"; fi
  while read -r l; do [ -z "$l" ] || a_voir "passe-$n" "$l"; done <<< "$(grep "^FAIL .*off by" "$S/passe-$n.log" 2>/dev/null)"
}
if veut glimmer; then
  lance glimmer-noyaux 420 "" glimmer-amd-check exact
  if [ "$(rc glimmer-noyaux)" = 1 ]; then faux "glimmer-noyaux : $(grep -m 1 FAIL "$S/glimmer-noyaux.log" | cut -c1-160)"; fi
  passe 24 24 A=1; passe 16 16 A=1; passe 12 12 A=1
fi
bilan

# ---- les serveurs, avec les lanceurs des utilisateurs ----
# serveur NOM MODELE DEMANDE... : une demande après l'autre ; chaque réponse est gardée.  calcul@7 : la septième fois
serveur() {
  local n="$1" g="$2" port d k i q f rate=0 suite_=0 la=; shift 2
  rm -f "${S:?}/reponses/${n:?}"-*
  case $g in
  qwen4) port=18477 d=qwen4; DRAFT="$QD" BIN="$ICI/bin/ds4-server" CARD=amd bash "$ICI/scripts/serve-qwen4-auto.sh" "$QM" $port & ;;
  nemochonk) port=18478 d=nemochonk; DS4_M5_PROFILE=1 MEMCAP=off BIN="$ICI/bin/ds4-server" CARD=amd bash "$ICI/scripts/serve-auto.sh" "$NM" $port & ;;
  *) port=18480 d=glimmer
    if [ -n "${SANS_BROUILLON:-}" ]; then
      case $g in 24) f=UD-Q4_K_XL ;; 16) f=Ortaria-16GB ;; 12) f=Ora-2.5bpw ;; esac
      "$ICI/bin/ds4-server" -m "$POIDS/Muse-Glimmer-1.5-30B-$f.gguf" --host 127.0.0.1 --port $port -c 65536 &
    else MODELS="$POIDS" KEEP=off PORT=$port bash "$ICI/scripts/serve-glimmer-radeon.sh" $g & fi ;;
  esac
  k=$!; trap "arrete $k" EXIT; trap 'exit 143' TERM
  for i in $(seq 400); do
    kill -0 $k 2>/dev/null || { echo "le serveur s'est arrêté"; return 1; }
    (exec 3<> /dev/tcp/127.0.0.1/$port) 2>/dev/null && { la=1; break; }; sleep 1
  done
  [ -n "$la" ] || { echo "le serveur n'écoute toujours pas après 400 s"; return 1; }
  echo "le serveur écoute"
  for q in "$@"; do
    f="$ICI/requetes/$d/${q%@*}.json"; exec 3<> /dev/tcp/127.0.0.1/$port || { echo "le serveur n'écoute pas"; return 1; }
    echo "demande $q"
    { printf 'POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: %d\r\nConnection: close\r\n\r\n' "$(wc -c < "$f")"; cat "$f"; } >&3
    timeout 150 cat <&3 > "$S/reponses/$n-$q.json"; exec 3>&-
    if recue "$n" "$q"; then suite_=0; else echo "$q : pas de réponse correcte"; rate=1; suite_=$((suite_ + 1)); fi
    kill -0 $k 2>/dev/null || { echo "le serveur s'est arrêté pendant $q"; return 1; }
    [ $suite_ -lt 2 ] || { echo "deux demandes de suite sans réponse : le reste n'est pas demandé"; return 1; }
  done
  trap - EXIT; arrete $k || rate=1                                 # NemoChonk écrit en partant ce qu'il a copié
  return $rate
}
recue() { [ "$(head -c 13 "$S/reponses/$1-$2.json" 2>/dev/null | tr -d '\0')" = "HTTP/1.1 200 " ]; }
arrete() {    # 30 secondes pour s'arrêter, puis de force
  local i; kill "$1" 2>/dev/null
  for i in $(seq 60); do kill -0 "$1" 2>/dev/null || { wait "$1" 2>/dev/null; return 0; }; sleep 0.5; done
  echo "le serveur ne s'est pas arrêté en 30 s : coupé de force"; kill -9 "$1" 2>/dev/null; wait "$1" 2>/dev/null; return 1
}
export -f serveur recue arrete
lancer() { local n="$1" g="$2" l="$3" e="$4"; shift 4; etape "$n" "$l" $e bash -c 'serveur "$@"' _ "$n" "$g" "$@"; bilan; }
# La réponse, sans ce que JSON ajoute ; MOTIF : un mot ou un nombre entier, pas un morceau (1391 n'est pas 391)
contenu() { grep -o '"content":"\([^"\\]\|\\.\)*' "$S/reponses/$1-$2.json" 2>/dev/null | sed 's/^"content":"//; s/\\u[0-9a-fA-F]\{4\}/ /g; s/\\[a-z]/ /g'; }
bon() { contenu "$1" "$2" | grep -qiE "(^|[^[:alnum:]])($3)([^[:alnum:]]|\$)"; }
juge() {      # NOM DEMANDE MOTIF : la réponse contient ce qu'il faut
  local m; [ -s "$S/reponses/$1-$2.json" ] || return 0
  if bon "$@"; then m="$1 $2 : juste"; else m="$1 $2 : À REGARDER, attendu $3 : $(contenu "$1" "$2" | cut -c1-120)"; dit "$m"; fi
  grep -qxF -- "$m" "$S/juges.txt" 2>/dev/null || echo "$m" >> "$S/juges.txt"
}
repond() {    # NOM : une erreur de calcul se verrait aux deux questions les plus simples.  Toute réponse reçue compte, même si l'étape a fini par un échec.
  local q m n=0
  for q in calcul:391 juste1:canberra; do m="${q#*:}"; q="${q%%:*}"; recue "$1" "$q" || continue; n=$((n + 1)); if bon "$1" "$q" "$m"; then return 0; fi; done
  [ $n = 0 ] || faux "$1 : aucune réponse juste aux questions les plus simples ($n reçues) ; voir reponses/$1-calcul.json"
}
suite() { [ "${SUITE:-1}" = 1 ] && [ "$(reste)" -ge 15 ]; }

# ---- 3. justesse des trois modèles, avec les réglages de départ ----
QM="$POIDS/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"; QD="$POIDS/dflash2.safetensors"; [ -f "$QD" ] || QD="$POIDS/model.safetensors"; export QM QD
QWEN=; if veut qwen4 && taille "$(basename "$QM")" 15537914144 && taille Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf 11520258240 && taille "$(basename "$QD")" 790326352; then QWEN=1; else dit "Qwen4 : PAS FAIT"; fi
NM="$POIDS/nano-iq2s-m5r2.gguf"; export NM; NEMO=
if veut nemochonk && taille nano-iq2s-m5r2.gguf 34755855616; then NEMO=1; else dit "NemoChonk : PAS FAIT"; fi
if [ -z "${VERSIONS:-}" ]; then
  if [ "$MIO" -ge 23000 ]; then VERSIONS="24 16 12"; elif [ "$MIO" -ge 15300 ]; then VERSIONS="16 12"; else VERSIONS="12"; fi
fi
GV=; if veut glimmer && taille dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf 1883987232 && taille mmproj-Muse-Glimmer-1.5-30B-INT4.gguf 1664293760; then
  for v in $VERSIONS; do case $v in
    24) taille Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf 15686273120 ;; 16) taille Muse-Glimmer-1.5-30B-Ortaria-16GB.gguf 14783441184 ;; 12) taille Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf 8878685888 ;; *) dit "version inconnue : $v"; false ;;
  esac && GV="$GV $v"; done
fi
[ -n "$GV" ] || dit "Glimmer : PAS FAIT"
set -- $GV; V1="${1:-}"

# la RAM que cet essai peut prendre : celle de la machine, et ce que laisse la limite du conteneur ou du service
libre=$(awk '/^MemAvailable:/{print int($2/1024)}' /proc/meminfo); haut="${CGROUP_TOP:-/sys/fs/cgroup}"; la="${CGROUP_AT-$(sed -n 's/^0:://p' /proc/self/cgroup 2>/dev/null)}"
l=$(group_left "$haut${la%/}" "$haut"); [ -z "$l" ] || [ "$l" -ge "$libre" ] || libre=$l
NG=disk; [ "$libre" -lt 40960 ] || NG=ram; dit "RAM disponible : $libre Mio, table n-gram de Qwen4 : $NG"
T=("@$ICI/textes/texte1.txt" "@$ICI/textes/texte2.txt" "@$ICI/textes/code1.txt" "@$ICI/textes/code2.txt")
if [ -n "$QWEN" ]; then
  # la première lecture des fichiers vient du disque : elle a sa propre limite
  etape disque 300 bash -c 'cat "$1" "$4" > /dev/null; [ "$3" = disk ] || cat "$2" > /dev/null' _ "$QM" "${QM/00001-of/00002-of}" $NG "$QD"
  lance logits 240 "NGRAMS=$NG" test_qwen4_run "$QM" 8192 2048 - "$S/logits.probs" "$ICI/ref/force.txt"
  if grep -q "are not numbers" "$S/logits.log" 2>/dev/null; then faux "logits : $(grep -m 1 "are not numbers" "$S/logits.log")"; fi
  if [ -s "$S/logits.probs" ]; then lance logits-compare 10 "" compare "$ICI/ref/nvidia24.probs" "$S/logits.probs"; juste logits-compare; fi
  lance brouillon 90 "DS4_QWEN4_DRAFT_GRAPH=1" test_qwen4_draft "$QD"
  if [ -n "$(brouillon_faux brouillon)" ]; then faux "brouillon : $(brouillon_faux brouillon)"; fi
  while read -r l; do [ -z "$l" ] || a_voir brouillon "$l"; done <<< "$(grep ".* FAILED$" "$S/brouillon.log" 2>/dev/null | grep -v "^[0-9]* FAILED$")"
fi
if [ -n "$NEMO" ]; then
  # 34 Go ne tiennent pas dans la mémoire de tout le monde : le serveur lit lui-même ; ici, seulement le débit du disque
  etape nemo-disque 60 bash -c 'dd if="$1" of=/dev/null bs=16M count=256 iflag=direct 2>&1 || dd if="$1" of=/dev/null bs=16M count=256 2>&1' _ "$NM"
  lancer nemo-juste nemochonk 420 A=1 calcul juste1; juge nemo-juste calcul 391; juge nemo-juste juste1 canberra; repond nemo-juste
fi
glimmer_juste() {   # VERSION : bonnes réponses, avec les blocs de départ
  local v="$1" f n="glimmer-$1-juste"; case $v in 24) f=UD-Q4_K_XL ;; 16) f=Ortaria-16GB ;; 12) f=Ora-2.5bpw ;; esac
  etape "glimmer-disque-$v" 300 bash -c 'cat "$1" > /dev/null' _ "$POIDS/Muse-Glimmer-1.5-30B-$f.gguf"
  lancer "$n" "$v" 300 A=1 calcul juste1 json image cherche
  juge "$n" calcul 391; juge "$n" juste1 canberra; juge "$n" json lisbon; juge "$n" image "rouges?|red"; juge "$n" cherche 48213; repond "$n"
}
[ -z "$V1" ] || glimmer_juste "$V1"
bilan; dit "la justesse est passée, $SECONDS s"

# ---- 4. vitesse des noyaux par taille de bloc ----
if veut qwen4; then lance blocs 150 "" sonde blocks "$LU"; fi
# le meilleur bloc de chaque format pour une réponse : moyenne géométrique d'un jeton et de quatre
grep -h "^BLOCK" "$S/blocs.log" 2>/dev/null | sed 's/BLOCK type *\([0-9]*\) *[^ ]* *\([0-9]*\) lanes: 9 experts *\([0-9.]*\) GB\/s, 9 experts for 4 tokens *\([0-9.]*\).*/\1 \2 \3 \4/' |
  awk '$3*$4 > m[$1] {m[$1] = $3*$4; b[$1] = $2} END {for (t in b) printf "DS4_AMD_BLOCK_%d=%d ", t, b[t]}' > "$S/reglages.txt"
REGLAGE="$(cat "$S/reglages.txt")"; dit "Qwen4, blocs retenus : ${REGLAGE:-aucun changement}"
if veut nemochonk; then lance nemo-blocs 100 "" sonde-nemo blocks "$LU"; fi
grep -h "DIAGNOSE" "$S/blocs.log" "$S/nemo-blocs.log" 2>/dev/null | sed 's/^/  sous 35 % : /' | tee -a "$S/journal.txt"
lignes() { cat "$S"/glimmer-blocs-*.log 2>/dev/null | grep "rows,\|columns,"; }
regle() { # version, noms de types : FEW et READ, le bloc au plus petit temps relatif sur les produits de cette version
  lignes | awk -F'\t' -v types=" $2 " '{w = $1; sub(/ *$/, "", w); split(w, a, /[ ,]+/); if (a[1] != "wmma" || !index(types, " " a[2] " ")) next
      s = w; sub(/.*, /, "", s); k = w; sub(/, [0-9,]*$/, "", k); t = $2 + 0; if (t <= 0) next; kind = (w ~ /columns/) ? "READ" : "FEW"; ms[kind, s, k] = t; shape[kind, s] = 1; prod[kind, k] = 1; if (!(k in best) || t < best[k]) best[k] = t}
    END {for (x in shape) {split(x, q, SUBSEP); sum = n = 0; for (y in prod) {split(y, r, SUBSEP); if (r[1] != q[1]) continue; if (!((q[1], q[2], r[2]) in ms)) {n = 0; break} sum += log(ms[q[1], q[2], r[2]]/best[r[2]]); n++}
      if (n && (!(q[1] in low) || sum/n < low[q[1]])) {low[q[1]] = sum/n; pick[q[1]] = q[2]}} for (z in pick) printf "DS4_GLIMMER_AMD_%s=%s ", z, pick[z]}' > "$S/reglage-$1.txt"
}
meilleurs() {
  lignes | awk -F'\t' -v lu="$LU" '{w = $1; sub(/ *$/, "", w); k = w; sub(/, [0-9,]*$/, "", k); g = $4 + 0; if (g > m[k]) {m[k] = g; b[k] = w}}
    END {for (k in b) printf "%-62s %5d Go/s %s%s\n", b[k], m[k], (lu > 0 ? sprintf("%.0f %%", 100*m[k]/lu) : ""), ((lu > 0 && k ~ /24 rows/ && m[k] < 0.35*lu) ? "  DIAGNOSTIC" : "")}' | sort > "$S/meilleurs.txt"
}
glimmer_blocs() {   # VERSION : les formats de cette version, puis le bloc retenu
  local t types; case $1 in 24) types="Q4_K" ;; 16) types="IQ3_S Q4_K" ;; 12) types="IQ2_XXS IQ2_S IQ3_XXS" ;; esac
  for t in $types; do lance "glimmer-blocs-$t" 170 "" glimmer-amd-check speed $t; done
  meilleurs; regle "$1" "${types/Q4_K/Q4_K_1}"; dit "Glimmer $1 Go, blocs retenus : $(cat "$S/reglage-$1.txt")"
}
[ -z "$V1" ] || glimmer_blocs "$V1"
bilan

# ---- 5. l'essentiel des trois modèles, avec les blocs retenus ----
C="NGRAMS=$NG $REGLAGE"
if [ -n "$QWEN" ]; then
  lance texte-1 200 "$C WAYS=2" test_qwen4_run "$QM" 32768 2048 "$QD" - - "${T[@]}"; bilan
  lance documents 200 "$C PREFILL_ONLY=1" test_qwen4_run "$QM" 40960 2048 "$QD" - - "@$ICI/textes/doc7K.txt" "@$ICI/textes/doc15K.txt" "@$ICI/textes/doc30K.txt"
  lancer qwen4-serveur qwen4 200 "$C" calcul; juge qwen4-serveur calcul 391; repond qwen4-serveur
fi
TX="texte1 texte2 texte3 texte4 texte5 texte6 texte7 texte8 code1 code2 code3 code4"
aller() { local t; for t in $TX; do echo "$t-1 $t-95"; done; }
retour() { local t; for t in $TX; do echo "$t-95 $t-1"; done; }
if [ -n "$NEMO" ]; then
  # top_p 1 puis 0,95 à chaque question ; nemo-2 dit l'inverse : l'ordre ne décide pas
  lancer nemo-1 nemochonk 900 A=1 calcul juste1 $(aller) lire7K lire15K lire30K cherche
  juge nemo-1 calcul 391; juge nemo-1 juste1 canberra; juge nemo-1 cherche 48213; repond nemo-1
fi
GT="texte1 texte2 texte3 texte4 texte5 texte6 texte7 texte8"; GC="code1 code2 code3 code4 code5 code6 code7 code8"; GL="lire7K-1 lire15K-1 lire30K-1 lire7K-2 lire15K-2 lire30K-2"
glimmer_vite() { lancer "glimmer-$1-regle-1" "$1" 400 "$(cat "$S/reglage-$1.txt")" calcul juste1 $GT $GC $GL; repond "glimmer-$1-regle-1"; }
[ -z "$V1" ] || glimmer_vite "$V1"
dit "l'essentiel est passé, $SECONDS s ; à lire dès maintenant : $S/BILAN.txt"

# ---- 6. la suite, tant qu'il reste du temps, ou au prochain lancement : les comparaisons, les autres tailles ----
if suite && [ -n "$NEMO" ]; then lancer nemo-2 nemochonk 700 A=1 $(retour); fi
if suite && [ -n "$QWEN" ]; then           # sans, avec, avec, sans hipGraph
  if [ -n "$(brouillon_graphe brouillon)" ]; then dit "hipGraph : PAS MESURÉ avec Qwen4, celui du brouillon est faux"; else
  lance graphes-1 200 "$C WAYS=2 DS4_QWEN4_GRAPHS=1" test_qwen4_run "$QM" 32768 2048 "$QD" - - "${T[@]}"
  lance graphes-2 200 "$C WAYS=2 DS4_QWEN4_GRAPHS=1" test_qwen4_run "$QM" 32768 2048 "$QD" - - "${T[@]}"
  fi
  lance texte-2 200 "$C WAYS=2" test_qwen4_run "$QM" 32768 2048 "$QD" - - "${T[@]}"; bilan
fi
if suite && [ -n "$V1" ]; then
  R="$(cat "$S/reglage-$V1.txt")"; passe 24-graphe 24 DS4_GLIMMER_AMD_GRAPH=1
  lancer "glimmer-$V1-depart-1" "$V1" 330 A=1 $GT $GC
  lancer "glimmer-$V1-graphe-1" "$V1" 330 "$R DS4_GLIMMER_AMD_GRAPH=1" $GT $GC
  lancer "glimmer-$V1-graphe-2" "$V1" 330 "$R DS4_GLIMMER_AMD_GRAPH=1" $GT $GC
  lancer "glimmer-$V1-depart-2" "$V1" 330 A=1 $GT $GC
  lancer "glimmer-$V1-regle-2" "$V1" 330 "$R" $GT $GC
fi
# NemoChonk avec les réglages d'une carte de 16 Go : beaucoup plus d'experts viennent de la RAM
if suite && [ -n "$NEMO" ]; then lancer nemo-16go nemochonk 900 VRAM_FREE_MIB=15900 calcul $(aller) lire7K; juge nemo-16go calcul 391; fi
petite() {    # Qwen4 sur une carte ramenée à 12 Go : une autre sonde garde le reste de la mémoire pendant ce temps
  local i mio=
  : > "$S/ballast.txt"; "$ICI/bin/sonde" ballast 11264 400 > "$S/ballast.txt" 2>&1 9>&- & BALLAST=$!
  for i in $(seq 60); do mio=$(sed -n 's/^LEFT \([0-9]*\).*/\1/p' "$S/ballast.txt"); [ -z "$mio" ] && kill -0 $BALLAST 2>/dev/null || break; sleep 1; done
  if [ -z "$mio" ] || [ "$mio" -gt 11776 ] || ! kill -0 $BALLAST 2>/dev/null; then dit "petite : PAS FAIT, la carte n'a pas été ramenée à 12 Go : ${mio:-?} Mio libres, $(tail -n 1 "$S/ballast.txt")"
  else
    dit "carte ramenée à 12 Go : $mio Mio libres"
    lance petite 240 "$C WAYS=1 DS4_QWEN4_LEND=1 DS4_QWEN4_PROFILE=$ICI/assets/qwen4-experts.bin" test_qwen4_run "$QM" 32768 2048 "$QD" "$S/petite.probs" "$ICI/ref/force.txt" "${T[0]}" "${T[2]}"
    kill -0 $BALLAST 2>/dev/null || { echo refusee > "$S/petite.rc"; dit "petite : REFUSÉE, la mémoire a été rendue avant la fin"; }
    if grep -q "packed: experts.* 100 % on the card" "$S/petite.log" 2>/dev/null; then echo refusee > "$S/petite.rc"; dit "petite : REFUSÉE, le programme n'a pas vu la place prise"; fi
  fi
  kill $BALLAST 2>/dev/null; wait $BALLAST 2>/dev/null; BALLAST=
  if [ -s "$S/petite.probs" ]; then lance petite-compare 10 "" compare "$ICI/ref/nvidia24.probs" "$S/petite.probs"; juste petite-compare; fi
}
if suite && [ -n "$QWEN" ] && [ "$(reste)" -gt 100 ]; then petite; fi
if suite; then
  if veut qwen4; then lance blocs-lds 150 "" sonde-lds blocks "$LU"; lance lots-points 60 "" sonde-points prompt; juste lots-points; fi
  if veut glimmer; then
    passe 24-points 24 DS4_GLIMMER_AMD_DOT=1; passe 12-points 12 DS4_GLIMMER_AMD_DOT=1
    lance glimmer-blocs-attention 100 "" glimmer-amd-check speed attention; meilleurs
  fi
  bilan
fi
if suite && [ -n "$V1" ]; then
  R="$(cat "$S/reglage-$V1.txt")"
  lancer "glimmer-$V1-points" "$V1" 240 "$R DS4_GLIMMER_AMD_DOT=1" $GL
  lancer "glimmer-$V1-sans-long" "$V1" 240 "$R DS4_GLIMMER_AMD_LONG=0" $GL
  lancer "glimmer-$V1-sans" "$V1" 400 "SANS_BROUILLON=1 $R" $GT $GC
  shift; for v in "$@"; do glimmer_juste "$v"; glimmer_blocs "$v"; glimmer_vite "$v"; done
  lancer "glimmer-$V1-cent" "$V1" 420 "$R" $(seq -f 'calcul@%g' 100)
  b=0; n=0; for f in "$S/reponses/glimmer-$V1-cent"-*.json; do [ -s "$f" ] || continue; n=$((n + 1)); q="${f##*-cent-}"; ! bon "glimmer-$V1-cent" "${q%.json}" 391 || b=$((b + 1)); done
  echo "Glimmer $V1 Go : $b réponses justes sur $n, 100 demandées" > "$S/cent.txt"; dit "$(cat "$S/cent.txt")"
fi
dit "fini en $SECONDS s ; à lire : $S/BILAN.txt"
