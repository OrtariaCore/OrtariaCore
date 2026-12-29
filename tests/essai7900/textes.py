#!/usr/bin/env python3
# The texts of the trial: textes.py OUT LINES7 LINES15 LINES30 REQUESTS.  The questions are those of the bench of the GeForce; the documents are made up here, always the same.
import json, pathlib, random, sys
out = sys.argv[1] + "/textes"
ask = {
    "texte1": "Raconte, en français et sans liste, la journée d'une restauratrice de tableaux qui découvre une signature inattendue sous un vernis ancien.",
    "texte2": "Explique à une personne curieuse, en plusieurs paragraphes sans liste, pourquoi les marées ne sont pas les mêmes en Méditerranée et sur l'Atlantique.",
    "code1": "Écris en Python un analyseur d'expressions arithmétiques (nombres, + - * /, parenthèses, moins unaire) par descente récursive, avec des tests unittest. Donne uniquement le code.",
    "code2": "Write a C++17 header-only thread pool with a submit() function returning std::future, graceful shutdown, and a short example in main(). Code only.",
}
for name, text in ask.items(): open(f"{out}/{name}.txt", "w", encoding="utf-8").write(text)
sites = "Valombre Kermarec Aubeterre Montfaline Sauverive Orgelet-Bas Plessac Tourmel Roquebrive Lindenau".split()
things = ["la pompe de relevage", "le convoyeur", "la chaudière", "le pont roulant", "la vanne nord", "le compresseur", "le portail est", "la balance à camions"]
facts = ["a été contrôlé sans défaut", "a redémarré après nettoyage", "attend une pièce commandée", "présente un bruit au démarrage", "consomme un peu plus que le mois dernier", "fonctionne de nouveau en automatique", "a été arrêté une heure pour graissage"]
people = "l'équipe du matin;l'équipe du soir;l'équipe de nuit;la gardienne;le chef d'atelier;l'apprenti;la technicienne".split(";")
for name, lines in (("doc7K", int(sys.argv[2])), ("doc15K", int(sys.argv[3])), ("doc30K", int(sys.argv[4]))):
    r = random.Random(name)
    body = [f"{i + 1}. Site de {r.choice(sites)}, {r.randrange(24):02d}h{r.randrange(60):02d} : {r.choice(things)} {r.choice(facts)} ; relevé {r.randrange(1000, 9999)}, vu par {r.choice(people)}." for i in range(lines)]
    open(f"{out}/{name}.txt", "w", encoding="utf-8").write("\n".join(body) + "\n\nRésume ce journal en trois phrases.")

# The requests to the servers.  Those of Glimmer are given; NemoChonk gets the same questions, each at top_p 1 and at 0.95.
ask, here = pathlib.Path(sys.argv[1], "requetes"), pathlib.Path(sys.argv[5])
def put(model, name, q): (ask/model).mkdir(parents=True, exist_ok=True); (ask/model/f"{name}.json").write_text(json.dumps(q))
for f in sorted(here.glob("*.json")):
    q = json.loads(f.read_text()); put("glimmer", f.stem, q); q["model"] = "nemochonk"
    if f.stem in ("calcul", "juste1", "cherche"): put("nemochonk", f.stem, q | {"reasoning_effort": "none"})
    elif f.stem.startswith("lire") and f.stem.endswith("-1"): put("nemochonk", f.stem[:-2], q)
    elif f.stem.startswith("texte") or f.stem in ("code1", "code2", "code3", "code4"):
        for name, p in (("1", 1), ("95", 0.95)): put("nemochonk", f"{f.stem}-{name}", q | {"top_p": p, "temperature": 1})
put("qwen4", "calcul", {"model": "qwen4", "messages": [{"role": "user", "content": "Combien font 17 fois 23 ? Réponds par le nombre seul."}], "max_tokens": 16, "temperature": 0, "reasoning_effort": "none"})
