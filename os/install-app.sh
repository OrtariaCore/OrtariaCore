#!/bin/sh
# The application is no longer here: OrtariaCore is the engine.
case "${ORTARIA_LANG:-${LC_ALL:-${LC_MESSAGES:-${LANG:-}}}}" in
fr*) cat <<'T'
L'application change de nom : elle revient bientôt, à part, sous le nom d'Ortaria.
OrtariaCore est maintenant le moteur seul. Rien n'a été installé ni changé sur votre ordinateur :
si vous avez déjà l'application 0.2.0, elle reste là, avec vos modèles et vos conversations.
Pour installer le moteur : https://github.com/OrtariaCore/OrtariaCore
T
;;
*) cat <<'T'
The application is changing its name: it comes back soon, on its own, as Ortaria.
OrtariaCore is now the engine only. Nothing was installed or changed on your computer:
if you already have the application 0.2.0, it stays there, with your models and your conversations.
To install the engine: https://github.com/OrtariaCore/OrtariaCore
T
;;
esac
