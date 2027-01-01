# OrtariaCore

**A local AI engine for three models, with an OpenAI-compatible API.** It chooses its settings from your card and your RAM. Free and open source.

OrtariaCore is the engine only. **Ortaria**, a separate application to chat with these models, is coming.

## Install in two steps

You need a GeForce RTX 3000, 4000 or 5000 with 8 GB or more, and the NVIDIA driver 580 or newer. Nothing else to install, and no administrator rights.

### 1. Install the engine

Linux, in a terminal:

```bash
curl -fsSL https://github.com/OrtariaCore/OrtariaCore/releases/latest/download/install.sh | sh
```

Windows, in PowerShell:

```powershell
irm https://github.com/OrtariaCore/OrtariaCore/releases/latest/download/install.ps1 | iex
```

It checks your card and your driver first, and says what is missing. **Windows is a test version: the engine starts there, but it has never run on a real graphics card under Windows.** The files are not signed.

### 2. Open OrtariaCore

The installation ends by offering it. Later, in any terminal:

```bash
ortariacore
```

It shows your computer and the model that suits it, and says why. Press Enter to download it, then it starts and answers a first question. The other models say "possible", "possible once memory is freed" (and how much is missing), or why they cannot run. A speed is shown only if it was measured on your card.

If memory is short, it lists your open applications and what closing each one would give back. You choose; it asks them to close, as their own cross would, and measures again. Nothing is ever closed by force, nor without your agreement.

You can leave it: the model keeps running. Open `ortariacore` again to stop it, or type `ortariacore stop`.

### Or with two commands

Get a model:

```bash
ortariacore get qwen4
```

| | Good for | Card | RAM | Download |
|---|---|---|---|---|
| `qwen4` | speed, small cards | 8 GB and more | 16 GB | 28.8 GB |
| `glimmer` | our first advice from 12 GB on, images | 12 GB and more | 16 GB | 12.4 to 19.2 GB |
| `nemochonk` | the largest of the three | 8 GB and more | 32 GB | 30.6 or 36.5 GB |

It takes the version for your card and your RAM, and checks the files. If it is cut, run the same command again: it goes on from where it was. Without a name, `ortariacore get` shows the advice and asks before it downloads.

Start it:

```bash
ortariacore run qwen4
```

The model takes about a minute to load. Leave this window open: Ctrl+C stops the engine and gives all its memory back. To start it without keeping a window: `ortariacore start qwen4`, then `ortariacore stop`.

## A first question

In another terminal, once the model is loaded:

```bash
ortariacore ask "Hello! Who are you?"
```

Or as your programs do:

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello! Who are you?"}],"max_tokens":200}'
```

In PowerShell:

```powershell
$q = '{"messages":[{"role":"user","content":"Hello! Who are you?"}],"max_tokens":200}'
(irm http://127.0.0.1:8080/v1/chat/completions -Method Post -ContentType 'application/json' -Body $q).choices[0].message.content
```

"Connection refused" means that the model is still loading.

## Connect another program

Any program that speaks to an OpenAI API can use the engine. Give it:

- **Address:** `http://127.0.0.1:8080/v1`
- **Key:** none. If the program insists, type anything.
- **Model:** the name that `curl http://127.0.0.1:8080/v1/models` shows.

[Settings of some programs](docs/CLIENTS.md). The engine has no password and listens to your own computer only.

## The commands

| Command | What it does |
|---|---|
| `ortariacore` | opens the screens: your computer, the advised model, download, start, stop, memory, settings |
| `ortariacore recommend` | the model that suits your computer, why, and what the others lack |
| `ortariacore memory [--close ID]` | what is needed, what is free, your open applications; asks those you name to close |
| `ortariacore perf on`, `off` | performance mode: more memory for the model, no sleep during an answer |
| `ortariacore start [model]`, `stop`, `status` | starts it without keeping a window, stops it, gives its state and its address |
| `ortariacore ask "…"` | one question, to check that it answers |
| `ortariacore logs`, `config`, `remove <model>` | the log of the engine, the settings, deletes a model |
| `ortariacore update` | looks for a new version, and installs it if you agree |
| `ortariacore get <model> [version]` | downloads a model: `qwen4`, `glimmer [24, 16 or 12]`, `nemochonk [normal or compact]` |
| `ortariacore run <model> [port] [context]` | starts it, on port 8080 unless you give another |
| `ortariacore run <model> --print` | only shows what it would start |
| `ortariacore list` | the models, their sizes, and those you have |
| `ortariacore doctor` | checks the card, the driver, the engine and the disk |
| `ortariacore uninstall` | removes it, and asks what to do with the models |

`ortariacore help` has them all. Options of the engine itself go after `--`, as in `ortariacore run qwen4 -- --cors`. For another program, add `--json`: [the format](docs/APP.md). Without a terminal, nothing is downloaded or closed unless the command says so.

## NemoChonk and the RAM

NemoChonk is larger than most cards: what does not fit on the card waits in RAM. `ortariacore get nemochonk` looks at both and takes one of two versions.

| Card | Free RAM | Version |
|---|---|---|
| 16 GB | about 23,700 MiB or more | normal |
| 16 GB | less | compact |
| 24 GB | about 15,600 MiB or more | normal |
| 24 GB | less | compact |
| 8 and 12 GB | | compact |

The compact version started and answered right with 17,500 MiB and with 16,500 MiB of free RAM. That was on 16 GB of an RTX 3090, the rest of its memory being taken; not on a real 16 GB card, nor on Windows. With 17,500 MiB, the normal version did not start: 3,652 MiB were missing.

If other programs take the RAM while the model loads, the engine gives up its optional copies, then stops and says how much is missing. Close some programs, then start it again. [What the messages mean](docs/SERVER.md#when-the-ram-is-short).

## Update

`ortariacore update`. It checks the file, asks before stopping a model that runs, and takes the version before back if the new one does not start it. From 1.2.1, run the line of step 1 again. The models stay, and nothing is downloaded twice.

## Uninstall

```bash
ortariacore uninstall
```

It asks whether to delete the models too.

## When something goes wrong

Start with `ortariacore doctor`: it shows what is missing.

| What you see | What to do |
|---|---|
| "No NVIDIA card answers" | Install the [NVIDIA driver](https://www.nvidia.com/drivers), 580 or newer, then restart. On Ubuntu: `sudo ubuntu-drivers install` |
| "ortariacore: command not found" | Open a new terminal. On Linux, the command is `~/.local/bin/ortariacore` |
| "MiB free on the card: … needed" | `ortariacore memory` shows what to close. Close games, browsers and other AI programs, then try again |
| "ram_short", or "not enough RAM" | Close some programs. For NemoChonk: `ortariacore get nemochonk compact` |
| The download stops | Run the same command again |
| Another program uses port 8080 | `ortariacore run qwen4 8081` |
| Not enough room on the disk | `MODELS=/another/folder ortariacore get qwen4`, and the same `MODELS` for `run` |

Still stuck? [Open an issue](https://github.com/OrtariaCore/OrtariaCore/issues) with what `ortariacore doctor` prints.

## The models

Each model has its own page: speed on every card we tried, memory, quality, comparisons, limits and commands.

| Model | Good for | Card | RAM | Files |
|---|---|---|---|---|
| **[Muse Glimmer 1.5 30B](https://github.com/OrtariaCore/Glimmer)** | our first advice from 12 GB on, images | 12 GB and more | 16 GB | [normal](https://huggingface.co/OrtariaCore/Glimmer-1.5-30B-GGUF) · [uncensored](https://huggingface.co/OrtariaCore/Glimmer-1.5-30B-Uncensored-GGUF) |
| **[Qwen4 35B-A3B](https://github.com/OrtariaCore/Qwen4)** | speed, small cards | 8 GB and more | 16 GB | [normal](https://huggingface.co/OrtariaCore/Qwen4-35B-A3B-GGUF) |
| **[NemoChonk Nano 95B-A7B](https://github.com/OrtariaCore/NemoChonk)** | the largest of the three | 8 GB and more | 32 GB | [normal](https://huggingface.co/OrtariaCore/NemoChonk-Nano-95B-GGUF) |

The uncensored files answer requests that the original refuses, harmful ones included. Whoever runs them answers for their use.

## What works today

| System | State |
|---|---|
| Linux, GeForce RTX 3000, 4000, 5000 | ready, NVIDIA driver 580 or newer |
| Windows, same cards | test version: it starts on Windows, and has never run on a graphics card there |
| Radeon | code here, no download yet: never run on a real Radeon card |

## Build it yourself

Linux, with the CUDA toolkit 13 and the NVIDIA driver 580 or newer:

```bash
git clone https://github.com/OrtariaCore/OrtariaCore
cd OrtariaCore
make cuda-rtx
```

Then one of the three:

```bash
# Qwen4, first version; for the Ungarbled one that `ortariacore get` takes, see its page
hf download OrtariaCore/Qwen4-35B-A3B-GGUF Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf dflash2.safetensors --local-dir models/qwen4
./scripts/serve-qwen4-auto.sh models/qwen4/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf 8080

# Muse Glimmer, 24 GB card (serve-glimmer-16gb.sh and serve-glimmer-12gb.sh for the others)
hf download OrtariaCore/Glimmer-1.5-30B-GGUF --local-dir models/glimmer
MODELS=models/glimmer PORT=8080 ./scripts/serve-glimmer.sh

# NemoChonk
hf download OrtariaCore/NemoChonk-Nano-95B-GGUF --local-dir models/nemochonk
./scripts/serve-auto.sh models/nemochonk 8080
```

These commands download every size; add a file name to `hf download` to take only yours. The API is at `http://127.0.0.1:8080/v1`.

The top of each script lists what can be changed: port, context, images, RAM limit. `./ds4-server --help` lists the options of the program itself.

## More

- Model pages, with all the figures: [Glimmer](https://github.com/OrtariaCore/Glimmer) · [Qwen4](https://github.com/OrtariaCore/Qwen4) · [NemoChonk](https://github.com/OrtariaCore/NemoChonk)
- [Muse Glimmer: files, sums, quality, limits](docs/MODELS.md#muse-glimmer-15-30b)
- [Qwen4](docs/QWEN4_35B.md)
- [NemoChonk on an RTX 3090: quality, long contexts, images](docs/NEMOCHONK.md), about its earlier 3-bit file
- [Radeon](docs/RADEON.md)

## Limits

- One request at a time, on one card.
- All these files are compressed: they are not the full-precision models.
- The engine was tried on an RTX 3090. The figures of the other cards come from rented computers and from earlier builds: see the pages of the models.

## Credits

- The original upstream README is kept as [`README-ds4-upstream.md`](README-ds4-upstream.md).
- **[antirez/ds4](https://github.com/antirez/ds4)** (DwarfStar) by Salvatore Sanfilippo and contributors: the engine this is built on (MIT).
- **Diego Carlino**: original Mistral 5 (Nano & Flash) support in ds4.
- **Mistral AI**: Mistral 5 Nano weights. Attribution notice: **2026 - Mistral**.
- GPTQ (Frantar et al.), GPTAQ, llama.cpp k-quants & imatrix: the methods behind the quant.
- **Muse Glimmer 1.5 30B**: **Meta** (weights, draft model, image encoder, chat template), **Unsloth** (24 GB file and draft file), **Kujirachan** (uncensored weights, made with CHiPS), **Ora Computing** (12 GB file), and **[ggml / llama.cpp](https://github.com/ggml-org/llama.cpp)** (file formats, conversion tools, and the kernels some of ours come from). Details in [`docs/MODELS.md`](docs/MODELS.md#credits-and-licenses).
- **Qwen4**: Qwen (original model), **ISTA-DASLab** (GSQ-RCO files, for NemoChonk too), **Unsloth** (second file), **RadixArk** (DFlash2 draft model), **Cold-Serve Labs** (Ungarbled v2).

## License

- Code: **MIT** (same as upstream ds4). The parts that come from llama.cpp are MIT too ([`licenses/llama.cpp-MIT.txt`](licenses/llama.cpp-MIT.txt)); the chat template of Muse Glimmer, rewritten in C in `ds4_glimmer_text.c`, is Meta's, under the [Apache License 2.0](licenses/Apache-2.0.txt).
- Muse Glimmer 1.5 weights: **Apache License 2.0**; Meta also publishes a [Usage Policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md) for the model.
- NemoChonk weights (GGUF): **Mistral 5 Ecosystem Open-Weight License**. The copyright notice, the permission notice and the attribution “2026 - Mistral” must be kept in all copies; see the [model card](https://huggingface.co/OrtariaCore/NemoChonk-Nano-95B-Q3K-GPTQ-GGUF) for the full text and the conditions for large companies and Model-as-a-Service use.
