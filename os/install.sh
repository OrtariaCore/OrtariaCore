#!/bin/sh
# OrtariaCore @VERSION@ for Linux: the engine and its command, for your account only, without administrator rights.
#   curl -fsSL https://github.com/OrtariaCore/OrtariaCore/releases/latest/download/install.sh | sh
#   ORTARIACORE_HOME=folder      where to put it (default: ~/.local/share/ortariacore)
#   ORTARIACORE_DOWNLOAD=address another place for the archive      ORTARIACORE_NO_CHECK=1   install without a card that fits
# Everything is in a function: a download cut in the middle runs nothing.
set -eu
main() {
    sum=@SUM_LINUX@
    file=ortaria-moteur-linux-nvidia-x64.tar.gz
    from=${ORTARIACORE_DOWNLOAD:-https://github.com/OrtariaCore/OrtariaCore/releases/download/@TAG@}
    home=${ORTARIACORE_HOME:-${XDG_DATA_HOME:-$HOME/.local/share}/ortariacore}
    case "${ORTARIA_LANG:-${LC_ALL:-${LC_MESSAGES:-${LANG:-}}}}" in fr*) fr=1 ;; *) fr= ;; esac
    say() { if [ "$fr" ]; then printf '%s\n' "$1"; else printf '%s\n' "$2"; fi; }
    stop() { say "$1" "$2" >&2; exit 1; }
    [ "$(uname -s)" = Linux ] && [ "$(uname -m)" = x86_64 ] ||
        stop "OrtariaCore demande un Linux 64 bits sur processeur Intel ou AMD." "OrtariaCore needs a 64-bit Linux on an Intel or AMD processor."
    for t in curl tar gzip sha256sum; do command -v $t > /dev/null || stop "Il faut le programme $t." "The program $t is needed."; done
    case "$home" in /?*) ;; *) stop "ORTARIACORE_HOME : un chemin complet, qui commence par /." "ORTARIACORE_HOME: a full path, that begins with /." ;; esac

    # The card and its driver, before a download of 500 MB.
    smi() { nvidia-smi --query-gpu="$1" --format=csv,noheader,nounits 2> /dev/null | head -n 1; }
    name=$(smi name || :); driver=$(smi driver_version || :); chip=$(smi compute_cap || :)
    major=${driver%%.*}; bad=
    case "$major" in
    ''|*[!0-9]*) bad=1; say "Aucune carte NVIDIA ne répond. OrtariaCore demande une GeForce RTX 3000, 4000 ou 5000 et le pilote NVIDIA 580 ou plus. S'il manque, installez-le (sous Ubuntu : sudo ubuntu-drivers install), redémarrez, puis relancez cette commande." \
            "No NVIDIA card answers. OrtariaCore needs a GeForce RTX 3000, 4000 or 5000 and the NVIDIA driver 580 or newer. If it is missing, install it (on Ubuntu: sudo ubuntu-drivers install), restart, then run this command again." >&2 ;;
    *)  if [ "$major" -lt 580 ]; then bad=1; say "$name : le pilote NVIDIA $driver est trop ancien, il faut la version 580 ou plus. Mettez-le à jour, redémarrez, puis relancez cette commande." \
            "$name: the NVIDIA driver $driver is too old, version 580 or newer is needed. Update it, restart, then run this command again." >&2; fi
        case "$chip" in [1-7].*|8.[0-5]) bad=1; say "$name : carte trop ancienne, il faut une GeForce RTX 3000, 4000 ou 5000." "$name: this card is too old, a GeForce RTX 3000, 4000 or 5000 is needed." >&2 ;; esac ;;
    esac
    [ -z "$bad" ] || [ -n "${ORTARIACORE_NO_CHECK:-}" ] || stop "Rien n'est installé." "Nothing is installed."
    [ "$bad" ] || say "Carte : $name, pilote $driver" "Card: $name, driver $driver"

    # The uninstallation erases what is ours by its name: never in a folder that is used for something else.
    [ -e "$home/.ortariacore" ] || [ -z "$(ls -A "$home" 2> /dev/null | grep -vx models)" ] ||
        stop "$home contient déjà autre chose. Choisissez un dossier vide pour ORTARIACORE_HOME." "$home already has other things in it. Choose an empty folder for ORTARIACORE_HOME."
    mkdir -p "$home"; : > "$home/.ortariacore"
    archive=$home/$file new=$home/.new
    trap 'rm -rf "$new"' EXIT; trap 'exit 1' INT TERM
    rm -rf "$new"; mkdir "$new"
    good() { [ -s "$archive" ] && [ "$(sha256sum "$archive" | cut -d' ' -f1)" = "$sum" ]; }
    get() { curl -fL --progress-bar --retry 5 "$@" -o "$archive" "$from/$file"; }
    say "Téléchargement d'OrtariaCore @VERSION@..." "Downloading OrtariaCore @VERSION@..."
    # What was begun goes on; a file that cannot go on, or is of another version, starts again.
    good || { [ -s "$archive" ] && get -C - && good; } || { rm -f "$archive"; get; } ||
        stop "Le téléchargement a échoué. Relancez cette commande." "The download failed. Run this command again."
    good || { rm -f "$archive"
        stop "Le fichier reçu n'est pas le bon : rien n'est installé. Relancez cette commande." "The file received is not the right one: nothing is installed. Run this command again."; }
    tar -xzf "$archive" -C "$new"
    [ -x "$new/ortaria-moteur/ortariacore" ] || stop "Archive incomplète : rien n'est installé." "The archive is not whole: nothing is installed."
    [ ! -e "$home/ortaria-moteur" ] || mv "$home/ortaria-moteur" "$new/old"
    mv "$new/ortaria-moteur" "$home/ortaria-moteur"
    rm -f "$archive"
    bin=$HOME/.local/bin
    mkdir -p "$bin"; ln -sfn "$home/ortaria-moteur/ortariacore" "$bin/ortariacore"
    say "OrtariaCore @VERSION@ est installé dans $home" "OrtariaCore @VERSION@ is installed in $home"
    go=ortariacore
    case ":$PATH:" in *":$bin:"*) ;; *)
        for rc in "$HOME/.bashrc" "$HOME/.zshrc"; do
            [ -f "$rc" ] || continue
            grep -qF '# ortariacore' "$rc" || printf '\nexport PATH="$HOME/.local/bin:$PATH" # ortariacore\n' >> "$rc"
        done
        go=$bin/ortariacore
        say "La commande ortariacore marchera dans les prochains terminaux. Dans celui-ci : $go" "The command ortariacore will work in the next terminals. In this one: $go" ;;
    esac
    # Where it is, for the programs that look for it.
    conf=${XDG_CONFIG_HOME:-$HOME/.config}/ortariacore
    { mkdir -p "$conf" && printf '%s\n' "$home" > "$conf/location"; } 2> /dev/null || :
    say "Ensuite : $go    il conseille un modèle pour votre ordinateur, le télécharge et le démarre." "Then: $go    it advises a model for your computer, downloads it and starts it."
    say "Ou, en deux commandes : $go get qwen4, puis $go run qwen4" "Or, in two commands: $go get qwen4, then $go run qwen4"
    # Our input is this script: the answer is read on the terminal, when there is one.
    if [ -t 1 ] && (: < /dev/tty) 2> /dev/null; then
        if [ "$fr" ]; then printf 'Ouvrir OrtariaCore maintenant ? (o/n) '; else printf 'Open OrtariaCore now? (y/n) '; fi
        read -r yes < /dev/tty || yes=
        case "$yes" in [oOyY]*) "$home/ortaria-moteur/ortariacore" < /dev/tty || : ;; esac
    fi
}
main
