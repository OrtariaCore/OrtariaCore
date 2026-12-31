# OrtariaCore

A local AI engine for three models, with an OpenAI-compatible API. It chooses its settings from your card and your RAM.

## The models

Each model has its own page: speed on every card we tried, memory, quality, comparisons, limits and commands.

| Model | Good for | Card | RAM | Files |
|---|---|---|---|---|
| **[Muse Glimmer 1.5 30B](https://github.com/OrtariaCore/Glimmer)** | our first advice from 12 GB on, images | 12 GB and more | 16 GB | [normal](https://huggingface.co/OrtariaCore/Glimmer-1.5-30B-GGUF) · [uncensored](https://huggingface.co/OrtariaCore/Glimmer-1.5-30B-Uncensored-GGUF) |
| **[Qwen4 35B-A3B](https://github.com/OrtariaCore/Qwen4)** | speed, small cards | 8 GB and more | 16 GB | [normal](https://huggingface.co/OrtariaCore/Qwen4-35B-A3B-GGUF) |
| **[NemoChonk Nano 95B-A7B](https://github.com/OrtariaCore/NemoChonk)** | the largest of the three | 8 GB and more | 32 GB | [normal](https://huggingface.co/OrtariaCore/NemoChonk-Nano-95B-GGUF) |

The uncensored files answer requests that the original refuses, harmful ones included. Whoever runs them answers for their use.

## Install

The application looks at your card, advises a model, downloads it and starts it.

[![Download for Windows](https://img.shields.io/badge/Download_for_Windows-002FA7?style=for-the-badge)](https://github.com/OrtariaCore/OrtariaCore/releases/latest/download/OrtariaCore-Windows.exe) [![Terminal version for Windows](https://img.shields.io/badge/Terminal_version_for_Windows-060608?style=for-the-badge)](https://github.com/OrtariaCore/OrtariaCore/releases/latest/download/OrtariaCore-Terminal-Windows.exe)

Open the file, and OrtariaCore installs itself for your account, without administrator rights. The files are not signed yet, so Windows may show a warning. **Windows is a test version: its engine has never run on a graphics card there.**

Or with one command:

| | Terminal | Window |
|---|---|---|
| Linux | `curl -fsSL https://github.com/OrtariaCore/OrtariaCore/releases/latest/download/install.sh \| sh` | `curl -fsSL https://github.com/OrtariaCore/OrtariaCore/releases/latest/download/install-app.sh \| sh` |
| Windows, PowerShell | `irm https://github.com/OrtariaCore/OrtariaCore/releases/latest/download/install.ps1 \| iex` | `irm https://github.com/OrtariaCore/OrtariaCore/releases/latest/download/install-app.ps1 \| iex` |

## What works today

| System | State |
|---|---|
| Linux, GeForce RTX 3000, 4000, 5000 | [engine ready to run](https://github.com/OrtariaCore/OrtariaCore/releases/tag/moteur-1.0.0), NVIDIA driver 580 or newer |
| Windows, same cards | [test engine](https://github.com/OrtariaCore/OrtariaCore/releases/tag/moteur-windows-1.0.0-test): it starts on Windows, and has never run on a graphics card there |
| Radeon | code here, no download yet: never run on a real Radeon card |

## Build and run

Linux, with the CUDA toolkit 13:

```bash
git clone https://github.com/OrtariaCore/OrtariaCore
cd OrtariaCore
make cuda-rtx
```

Then one of the three:

```bash
# Qwen4
hf download OrtariaCore/Qwen4-35B-A3B-GGUF --local-dir models/qwen4
./scripts/serve-qwen4-auto.sh models/qwen4/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf 8080

# Muse Glimmer, 24 GB card (serve-glimmer-16gb.sh and serve-glimmer-12gb.sh for the others)
hf download OrtariaCore/Glimmer-1.5-30B-GGUF --local-dir models/glimmer
MODELS=models/glimmer PORT=8080 ./scripts/serve-glimmer.sh

# NemoChonk
hf download OrtariaCore/NemoChonk-Nano-95B-GGUF --local-dir models/nemochonk
./scripts/serve-auto.sh models/nemochonk 8080
```

These commands download every size; add a file name to `hf download` to take only yours. The API is at `http://127.0.0.1:8080/v1`.

The engine does not need the application: these scripts are all it takes. Each one prints the settings it chose, then loads the model, a minute or so for NemoChonk. It is ready when this answers:

```bash
curl http://127.0.0.1:8080/v1/models
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello"}],"max_tokens":200}'
```

- Any program that speaks to an OpenAI API can use that address; it asks for no key. [Settings of some of them](docs/CLIENTS.md).
- Ctrl+C stops the server and gives all its memory back.
- The top of each script lists what can be changed: port, context, images, RAM limit. `PRINT=1 ./scripts/serve-auto.sh …` shows the settings for NemoChonk without starting. NemoChonk stays under 24 GiB of RAM; `MEMCAP=off` takes that limit away.
- `./ds4-server --help` lists the options of the program itself, for a start without the scripts.
- Too little RAM: the engine gives up its optional copies, then stops and says how much is missing. [What the messages mean](docs/SERVER.md#when-the-ram-is-short).

## More

- Model pages, with all the figures: [Glimmer](https://github.com/OrtariaCore/Glimmer) · [Qwen4](https://github.com/OrtariaCore/Qwen4) · [NemoChonk](https://github.com/OrtariaCore/NemoChonk)
- [Muse Glimmer: files, sums, quality, limits](docs/MODELS.md#muse-glimmer-15-30b)
- [Qwen4](docs/QWEN4_35B.md)
- [NemoChonk on an RTX 3090: quality, long contexts, images](docs/NEMOCHONK.md), about its earlier 3-bit file
- [Radeon](docs/RADEON.md)

## Limits

- One request at a time, on one card.
- All these files are compressed: they are not the full-precision models.
- The published engine was tried again with Qwen4 only, on an RTX 3090.

## Credits

- The original upstream README is kept as [`README-ds4-upstream.md`](README-ds4-upstream.md).
- **[antirez/ds4](https://github.com/antirez/ds4)** (DwarfStar) by Salvatore Sanfilippo and contributors: the engine this is built on (MIT).
- **Diego Carlino**: original Mistral 5 (Nano & Flash) support in ds4.
- **Mistral AI**: Mistral 5 Nano weights. Attribution notice: **2026 - Mistral**.
- GPTQ (Frantar et al.), GPTAQ, llama.cpp k-quants & imatrix: the methods behind the quant.
- **Muse Glimmer 1.5 30B**: **Meta** (weights, draft model, image encoder, chat template), **Unsloth** (24 GB file and draft file), **Kujirachan** (uncensored weights, made with CHiPS), **Ora Computing** (12 GB file), and **[ggml / llama.cpp](https://github.com/ggml-org/llama.cpp)** (file formats, conversion tools, and the kernels some of ours come from). Details in [`docs/MODELS.md`](docs/MODELS.md#credits-and-licenses).
- **Qwen4**: Qwen (original model), **ISTA-DASLab** (GSQ-RCO files, for NemoChonk too), **Unsloth** (second file) and **RadixArk** (DFlash2 draft model).

## License

- Code: **MIT** (same as upstream ds4). The parts that come from llama.cpp are MIT too ([`licenses/llama.cpp-MIT.txt`](licenses/llama.cpp-MIT.txt)); the chat template of Muse Glimmer, rewritten in C in `ds4_glimmer_text.c`, is Meta's, under the [Apache License 2.0](licenses/Apache-2.0.txt).
- Muse Glimmer 1.5 weights: **Apache License 2.0**; Meta also publishes a [Usage Policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md) for the model.
- NemoChonk weights (GGUF): **Mistral 5 Ecosystem Open-Weight License**. The copyright notice, the permission notice and the attribution “2026 - Mistral” must be kept in all copies; see the [model card](https://huggingface.co/OrtariaCore/NemoChonk-Nano-95B-Q3K-GPTQ-GGUF) for the full text and the conditions for large companies and Model-as-a-Service use.
