# Driving OrtariaCore from another program

For the application Ortaria, and for any program that wants to get a model, start it and watch it without doing that work again.
Everything goes through the command `ortariacore … --json`: no library, no service, no port other than the one of the model.
`tests/test_cli.py` checks what is written here. The examples are real outputs, with a pretended card, small false model files, and the
paths and long lists shortened.

- **Format: 1.** Every object carries `"format": 1`. Fields may be added without changing it: ignore those you do not know. It changes only
  when a field goes away or changes its meaning.
- **One object a line**, in UTF-8, on the standard output. `get`, `update` and `ask` give several lines, the last one says how it ended; the
  other commands give one.
- **Sentences** (`title`, `help`, `why`, `reason`, `…_text`) are ready to be shown, in French or English: `ORTARIA_LANG=fr` or `en` chooses,
  then the setting `lang`, then the system. Decide with the codes and the numbers, never with the sentences.
- **MiB** for memory (`need`, `free`, `lacks`, `card`, `ram`, `…_mib`), **bytes** for files and disks (`bytes`, `have`, `done`, `total`,
  `…_bytes`).
- **Nothing is downloaded, closed or removed by surprise**: with `--json` no question is asked; what needs an agreement is refused with the
  code 5 until you add `--yes`. Ask your user first.

## Finding an installation

An installation is a folder that holds:

| | |
|---|---|
| `.ortariacore` | the mark of the installer. Without it, this is not an installation: leave it alone |
| `ortaria-moteur/` | the program `ortariacore` (`.exe`) and the engine |
| `models/` | the models, unless the setting `models_dir` says otherwise |
| `config.json` | the settings |
| `logs/engine.log` | what the engine writes; `engine.log.1` is the time before |
| `run.json`, `lock`, `conversations/` | the model that runs, the lock, what the engine has already read |

Look in this order, and take the first folder that has the mark:

1. the path written in the file **`location`** (one line, UTF-8), which the installer writes since 1.2.2:
   Linux `${XDG_CONFIG_HOME:-~/.config}/ortariacore/location`, Windows `%APPDATA%\OrtariaCore\location`;
2. the default folder: Linux `${XDG_DATA_HOME:-~/.local/share}/ortariacore`, Windows `%LOCALAPPDATA%\OrtariaCore`;
3. for a 1.2.1 put elsewhere: on Linux the link `~/.local/bin/ortariacore` leads to `<folder>/ortaria-moteur/ortariacore`; on Windows
   `<folder>\ortaria-moteur` is in the user's `Path`.

Then ask it who it is, and always start it by its full path:

```
$ ortariacore version --json
{"format":1,"version":"1.2.3","installed":true,"root":"/home/me/.local/share/ortariacore","engine":"/home/me/.local/share/ortariacore/ortaria-moteur","engine_ready":true,"models_dir":"/home/me/.local/share/ortariacore/models","settings":"/home/me/.local/share/ortariacore/config.json","log":"/home/me/.local/share/ortariacore/logs/engine.log"}
```

`installed` is false for an archive unpacked by hand: it works, but cannot update itself. `engine_ready` is false when the engine is not
beside the program. **1.2.1 answers `OrtariaCore 1.2.1`, without JSON**: run the installer again to get these commands; the models stay.

To install OrtariaCore, run `install.sh` or `install.ps1` of the release, as the README says. They ask nothing when there is no terminal.

## Exit codes and errors

| Code | Meaning |
|---|---|
| 0 | done |
| 1 | failed: see `error` |
| 2 | wrong command, or a setting that does not take this value |
| 3 | no model runs (`status`, `ask`) |
| 4 | busy: another download, start, removal or update is under way |
| 5 | nothing was done, an agreement is needed: add `--yes` |
| 6 | memory is short: closing applications may be enough |
| 7 | the disk is full, or would be |
| 8 | the network, or the address, does not answer |
| 9 | not possible on this computer (card, driver, RAM) |
| 130 | cancelled |

An error is the last object of the output:

```
$ ortariacore get glimmer-12 --json          (no network)
{"format":1,"error":{"code":"network","title":"La connexion a été interrompue.","help":"Le téléchargement reprendra au même endroit.","raw":"curl: (7) Failed to connect to 127.0.0.1 port 9 after 0 ms: Couldn't connect to server","retry":true}}
```

`title` and `help` are for the user, `raw` for the details (English), `retry` says whether doing it again can help. `help` and `raw` may be
missing.

| `code` | |
|---|---|
| `usage`, `setting` | wrong words, wrong value |
| `needs_yes`, `running` | `--yes` is needed; `running`: because a model runs, which would be stopped |
| `off` | no model runs |
| `busy` | the lock is held |
| `not_installed` | the model is not on the disk |
| `memory`, `ram_pin_failed`, `ram_short` | memory is short; with `memory`, show « free some memory » |
| `disk`, `full` | room on the disk |
| `network`, `gone`, `no_curl`, `sum` | download: cut, address not found, `curl` missing, damaged file (deleted) |
| `no_card`, `no_driver`, `old_driver`, `old_card`, `no_avx2`, … | the computer, the same words as `pc.problem` |
| `small_card`, `small_ram`, `bad_card`, … | the model on this computer, the same words as `others[].code` |
| `stopped`, `slow`, `silent`, `wrong`, `server`, `long` | the engine stopped while starting, does not answer, or refused |
| `engine_missing`, `no_engine` | no engine in the folder, or none for this system |
| `unmarked`, `archive`, `unlaid` | update: not an installation, wrong archive, the new version did not start the model |
| `cancelled`, `permission`, `folder`, `other` | |

## The lock

One work at a time on an installation, whoever asks: `get`, `start`, `remove` and `update` hold the file `lock` of the folder (`flock` on
Linux, `LockFileEx` on Windows) and give the code 4, `busy`, when another one has it. It goes with the program that holds it, even killed.
`recommend`, `list`, `status`, `memory`, `logs` and `config` never wait for it. You do not have to take it yourself.

## The computer, the advice

```
$ ortariacore recommend --json
{"format":1,
 "pc":{"os":"windows","system":"…","arch":"amd64","cpu":"…","cores":8,"avx2":true,"ram_total_mib":32600,"ram_free_mib":17920,"disk_free_bytes":400000000000,
       "gpus":[{"index":0,"vendor":"nvidia","name":"RTX 5070 Ti","total_mib":16303,"free_mib":15825,"driver":"600.1","compute":"12.0"}]},
 "rows":[{"group":"card","name":"Carte graphique","value":"RTX 5070 Ti"},{"group":"card","name":"Mémoire vidéo","value":"15,5 Go libres sur 15,9 Go"},…],
 "engine":"there",
 "reason":"Cette version de Glimmer est adaptée à votre carte de 16 Go.",
 "best":{"id":"glimmer-16","kind":"glimmer","name":"Glimmer 16 Go","full_name":"Muse Glimmer 1.5 30B","about":"Un modèle polyvalent pour discuter, apprendre et créer.",
         "ok":true,"possible":false,"recommended":true,"installed":false,"current":false,"sees":true,"lacks_images":false,
         "download_bytes":18331722176,"download":"18,3 Go","disk_bytes":18331722176,"disk":"18,3 Go","ram":"16 Go","context":262144,"context_text":"262 144 jetons",
         "license":"Apache-2.0","license_url":"https://…",
         "speed":{"card":"RTX 5070 Ti","text":110,"code":222,"read":3138,"time_300":"4 secondes"},
         "gauge":{"verdict":"fits","says":"Tiendra","card":{"need":14904,"free":15825,"lacks":0,"total":16303,…},"ram":{"need":6000,"free":17920,"lacks":0,"total":32600,…}},
         "uncensored":{"id":"glimmer-16-uncensored","ok":true,"possible":false,"installed":false,"current":false}},
 "choices":[…the best one, then the others that fit now…],
 "others":[{"id":"nemochonk-s","name":"NemoChonk","ok":false,"possible":true,"code":"lack_ram","why":"Il faut 21,6 Go de mémoire vive libre, vous en avez 17,5.",
            "gauge":{"verdict":"frees","says":"Tiendra en libérant 4,1 Go de mémoire vive","ram":{"need":22075,"free":17920,"lacks":4155,…},…},…},
           {"id":"glimmer-24","ok":false,"possible":false,"code":"small_card","why":"Il faut une carte de 24 Go, la vôtre a 16 Go.",…}]}
```

- `best` is null when nothing fits now; the exit code is then 9 and the object is still whole.
- `choices`: what fits now. `others`: what does not. `possible: true`: it would fit once programs are closed, `code` is `lack_vram` or
  `lack_ram`. `possible: false`: `small_card`, `small_ram`, `lack_disk`, `bad_card`, `not_online`, `untested`, `launcher`.
- `download_bytes` is what is left to download. `installed`: its files are all there. `current`: the one that `start` takes.
- **`speed` is there only if it was measured on this very card**, in tokens a second. Missing: say « not measured », never estimate.
  All of them were measured under Linux so far: when `pc.os` is `windows`, say so. `speed.note`, when it is there, is a sentence to show.
- `pc.problem` is a word (`no_card`, `no_driver`, `old_driver`, `old_card`, …) when the computer itself stands in the way; `problem` and
  `help`, beside `pc`, say it in sentences.
- `free_mib: -1` and `disk_free_bytes: -1`: not known.
- It takes about a second, mostly `nvidia-smi`. The launcher inside the program is asked what fits: these are the figures it will use.

## The models on the disk

```
$ ortariacore list --json
{"format":1,"models_dir":"/home/me/.local/share/ortariacore/models",
 "models":[{"id":"glimmer-16","model":"glimmer","name":"Glimmer 16 Go","version":"Normale","uncensored":false,
            "installed":true,"whole":true,"current":true,"sees":true,"bytes":18331722176,"have":18331722176,
            "license":"Apache-2.0","license_url":"https://…",
            "files":[{"name":"Muse-Glimmer-1.5-30B-Ortaria-16GB.gguf","path":"/home/me/…/models/glimmer/Muse-Glimmer-1.5-30B-Ortaria-16GB.gguf","bytes":…,"have":…,"there":true},…]},…]}
```

Nothing is measured: it is immediate. Versions may share files: `have` can be more than 0 for a version that nobody asked for. `installed`:
it can start; `whole`: nothing is left to download (images too). Models that 1.2.1 downloaded are found as they are.

## Downloading

```
$ ortariacore get glimmer-16 --json
{"format":1,"step":"space","done":0,"total":0,"rate":0.0}
{"format":1,"step":"model","file":"Muse-Glimmer-1.5-30B-Ortaria-16GB.gguf","done":171000,"total":1026000,"rate":0.0}
{"format":1,"step":"model","file":"mmproj-Muse-Glimmer-1.5-30B-INT4.gguf","done":859500,"total":1026000,"rate":0.0}
{"format":1,"step":"check","file":"Muse-Glimmer-1.5-30B-Ortaria-16GB.gguf","done":342000,"total":1026000,"rate":0.0}
{"format":1,"step":"ready","model":"glimmer-16","already":false}
```

`done` and `total` are for the whole version, `rate` is in bytes a second (0: not known yet), `left` in seconds when it is known. At most
eight lines a second.

- Naming a model is an agreement: no `--yes`. Without a name, `get --json` needs `--yes` and takes the advised one.
- **To cancel**: SIGINT or SIGTERM on Linux, or simply end the process, on both systems: its `curl` ends with it. **To resume**: the same
  command; it goes on from where it was. Files are named `….part` until their SHA-256 is right.
- A version that can never run here is refused (code 9) before any download; one that only needs programs to be closed is accepted.
- `get` does not start the model.

Removing one gives the bytes back; files that another version uses stay:

```
$ ortariacore remove glimmer-16 --json
{"format":1,"error":{"code":"running","title":"Un modèle est en marche.","help":"Arrêtez-le d'abord : ortariacore stop. Ou ajoutez --yes pour l'arrêter maintenant.","raw":"a model is running","retry":true}}
$ ortariacore remove glimmer-16 --yes --json
{"format":1,"model":"glimmer-16","freed":1026000}
```

With `--yes`, the model is stopped first if it is the one that runs.

## Starting, stopping, watching

```
$ ortariacore start glimmer-16 --json
{"format":1,"version":"1.2.3","state":"running","running":true,"answers":true,"model":"glimmer-16","name":"Glimmer 16 Go","installed":true,"uncensored":false,"sees":true,
 "port":8080,"url":"http://127.0.0.1:8080/v1","api_model":"muse-glimmer","context":262144,"pid":1147922,"since":"2027-01-01T17:57:34+01:00","perf":false,
 "log":"/home/me/.local/share/ortariacore/logs/engine.log"}
```

- `start` comes back when the model answers: from seconds to several minutes the first time. During that time `status` gives
  `"state":"starting"` and `logs` the last lines. Without a name: the one in use. The name that is started becomes the one in use.
- The model outlives the command and your program. If this model runs already, `start` gives its state; if another one runs, it is stopped.
- If the port of the settings is taken, the next free one is used (49 tries): **read `url`**, never build it.
- Memory lacks: code 6, `"code":"memory"`. Show `memory` (below). `--anyway` tries all the same when only RAM lacks.
- `status` gives the same object, with code 3 and `"state":"stopped"` when nothing runs. It also sees a model started by `ortariacore run`.
- `stop` gives the object too; stopping twice is not an error.
- The address is compatible with OpenAI, without a key, for this computer only. Put `"ephemeral": true` in a request that must leave no
  trace on the disk.

```
$ ortariacore ask "Tu es là ?" --json
{"format":1,"text":"Bonjour"}
{"format":1,"text":" ! Je"}
…
{"format":1,"answer":"Bonjour ! Je suis le faux modèle, et je réponds bien.","full":false,"speed":{"tokens":11,"seconds":0.40,"rate":24.9}}
```

One question, to see that it answers; `-` reads it from the standard input. `full`: the answer was cut by the length of the context.

```
$ ortariacore logs -n 2 --json
{"format":1,"path":"/home/me/.local/share/ortariacore/logs/engine.log","lines":["Muse Glimmer : 15313 Mio libres sur 16303, version 16 Go, contexte 262144.","ds4: loading"]}
```

## Memory and open applications

```
$ ortariacore memory glimmer-16 --json
{"format":1,"id":"glimmer-16","name":"Glimmer 16 Go","enough":false,"anyway":false,
 "card":{"need":14648,"free":12700,"lacks":1948,"need_text":"14,3 Go","free_text":"12,4 Go","lacks_text":"1,9 Go"},
 "ram":{"need":6000,"free":15600,"lacks":0,"need_text":"5,9 Go","free_text":"15,2 Go","lacks_text":"0 Mo"},
 "apps":[{"id":"browser","name":"Navigateur","card":2600,"card_text":"2,5 Go","ram":9000,"ram_text":"8,8 Go","always":false},…],
 "card_known":true,"left":[],"always":false}
```

Code 0 when there is enough, 6 when not. Without a name: the model in use, else the advised one. `apps[].card` is null and `card_known`
false when the system does not say what each application takes on the card: say so, do not write 0. `anyway`: only RAM lacks, and its need is
computed. `lighter`, when it is there, is a smaller version that fits now.

`--close ID` (repeat it) asks the applications that **your user has chosen** to close, as the cross of their window does, then waits 12
seconds at most and measures again. Nothing is ever closed by force: those that stay are in `left`, perhaps because they ask whether to save.
Naming them is the agreement. `--always` also closes them before each start, when memory lacks; the setting `close_before` gives the list,
and `config close_before ""` empties it. System programs, terminals, the desktop and Ortaria itself are never listed.

```
$ ortariacore memory glimmer-16 --close browser --close drawing --json
{"format":1,"id":"glimmer-16","enough":true,"card":{"need":14648,"free":15300,"lacks":0,…},"left":["Dessin"],…}
```

The performance mode closes the applications named, starts the model (again) if it gains from it, and prevents sleep during an answer. `on`
starts the model even if it did not run. `gained` is ready to be shown, and says only what was measured:

```
$ ortariacore perf on --close browser --json
{"format":1,"on":true,"gained":["Libérés, mesuré : 2,5 Go sur la carte et 8,8 Go de mémoire vive.","Longueur de conversation possible : 65 536 jetons."],"left":[]}
$ ortariacore perf off --json
{"format":1,"on":false,"gained":[],"left":[]}
```

`perf --json` only reads.

## Settings

One file, `config.json`, for the terminal and for the application. Read and write it by the command; it is written whole beside, then takes
the place of the old one, and **the keys that OrtariaCore does not know are kept**. If you have settings of your own about the engine, you may
put them there under a key that starts with `app_`; write the file the same way (read it again, change your keys, write beside, rename).

```
$ ortariacore config --json
{"format":1,"path":"/home/me/.local/share/ortariacore/config.json","settings":{"model":"glimmer-16","models_dir":"/home/me/.local/share/ortariacore/models","port":8080,"lang":"fr","theme":"","calm":false,"close_before":[{"id":"browser","name":"Navigateur"}]}}
$ ortariacore config port 8090 --json          (gives all of them again)
```

| Setting | |
|---|---|
| `model` | the one in use, null when there is none |
| `models_dir` | another folder for the models. Those already there are not moved; `MODELS=folder` in the environment comes first |
| `port` | 1024 to 65000, 8080 when nothing is chosen; for the next start |
| `lang` | `fr`, `en`; what is used now when nothing is chosen |
| `theme`, `calm` | for the screens of the terminal: `light`, `dark`; no movement |
| `close_before` | see above; only `""` can be written |

An empty value (`""`) gives a setting back what it is when nothing is chosen. A wrong one: code 2, and nothing changes.

## Updates

```
$ ortariacore update --check --json
{"format":1,"current":"1.2.3","latest":"1.2.4","newer":true}
$ ortariacore update --yes --json
{"format":1,"step":"download","done":7868763,"total":15737527,"rate":0.0}
{"format":1,"step":"check",…} {"format":1,"step":"unpack",…} {"format":1,"step":"try",…} {"format":1,"step":"replace",…} {"format":1,"step":"start","line":"ds4: loading",…}
{"format":1,"step":"ready","before":"1.2.3","version":"1.2.4"}
```

- OrtariaCore never looks for an update by itself. With nothing newer, `update --yes` gives the object of `--check` and code 0.
- Without `--yes`: code 5, `needs_yes`, or `running` when a model would have to be stopped.
- The archive is checked against the SHA-256 published in the `SHA256SUMS` of the release, read over HTTPS, and tried in its own folder before
  anything is replaced. Until `replace` it can be cancelled, and goes on later from where it was.
- A model that runs is stopped, and started again with the new version. If that fails, **the version before takes its place again** and
  starts the model: code 1, `unlaid`. If no model ran, the version before is kept until the next start, for the same reason. A computer that
  goes off in the middle is put right by the next `update`.
- Models and settings do not move. The program you called is replaced: call it again for what follows, and read `version --json` again.

## Uninstalling

`ortariacore uninstall --yes` removes the engine and keeps the models; `--delete-models` removes them too. It answers in sentences, not in
JSON, and its exit code is 0 when it is done. It stops a model that runs (with `--yes` only), and touches nothing of the application. In
return, uninstalling the application must leave this folder alone.

## For your own tests

`ORTARIA_SIMULATE="name=RTX_5070_Ti total=16303 free=15825 ram=17920 ram_total=32600 disk=400 driver=600.1 compute=12.0 windows=1"` pretends another
computer (`kind=none`, `kind=amd`…); `ORTARIACORE_HOST` and `ORTARIACORE_RELEASES` are other addresses for the models and the releases;
`ORTARIA_APPS_ONLY=folder` shows only the applications whose program is in that folder. `tests/test_cli.py` has a false engine, a false site
and false applications that can be reused.
