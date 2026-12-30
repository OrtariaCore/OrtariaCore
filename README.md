# OrtariaCore

A local AI engine for three models, with an OpenAI-compatible API. It chooses its settings from your card and your RAM.

| Model | Good for | Card | RAM | Files |
|---|---|---|---|---|
| **Muse Glimmer 1.5 30B** | best quality of the three, images | 12 GB and more | 16 GB | [normal](https://huggingface.co/OrtariaCore/Glimmer-1.5-30B-GGUF) · [uncensored](https://huggingface.co/OrtariaCore/Glimmer-1.5-30B-Uncensored-GGUF) |
| **Qwen4 35B-A3B** | speed, small cards | 8 GB and more | 16 GB | [normal](https://huggingface.co/OrtariaCore/Qwen4-35B-A3B-GGUF) |
| **NemoChonk Nano 95B-A7B** | the largest of the three | 8 GB and more | 32 GB | [normal](https://huggingface.co/OrtariaCore/NemoChonk-Nano-95B-GGUF) |

The uncensored files answer requests that the original refuses, harmful ones included. Whoever runs them answers for their use.

## What works today

| System | State |
|---|---|
| Linux, GeForce RTX 3000, 4000, 5000 | [engine ready to run](https://github.com/OrtariaCore/OrtariaCore/releases/tag/moteur-1.0.0), NVIDIA driver 580 or newer |
| Windows, GeForce | code here, no download yet: never run on a real Windows PC |
| Radeon | code here, no download yet: never run on a real Radeon card |

## Speed

Tokens per second under Linux, one request at a time: prose / code / reading a prompt of about 7,500 tokens. Medians, 28 and 29 December 2026.

| Card | Qwen4 | NemoChonk | Muse Glimmer |
|---|---:|---:|---:|
| RTX 5090 32 GB | 343 / 597 / 14,010 | 381 / 409 / 8,455 | 216 / 564 / 8,777 |
| RTX 4090 24 GB | 263 / 464 / 9,912 | 238 / 259 / 4,581 | 124 / 294 / 6,281 |
| RTX 3090 24 GB | 209 / 343 / 5,246 | 198 / 213 / 3,039 | 107 / 302 / 3,095 |
| RTX 5070 Ti 16 GB | 238 / 438 / 7,749 | 173 / 188 / 3,002 | 110 / 222 / 3,138 |
| RTX 5070 12 GB | 177 / 354 / 5,599 | 163 / 175 / 2,004 | not measured with the final version |
| RTX 3060 12 GB | 92 / 154 / 1,738 | not measured | 42 / 108 / 868 |
| RTX 3070 8 GB | 99 / 145 / 2,688 | 77 / 81 / 1,085 | does not fit |
| RTX 4060 Ti 8 GB | 81 / 109 / 2,090 | not measured | does not fit |

- Each size of card has its own files: NemoChonk uses `IQ2_S` from 16 GB on and `IQ2_XXS` below; Glimmer has a file for 24, 16 and 12 GB. Smaller files are less precise.
- NemoChonk was measured at `top_p` 1. At 0.95 it lost up to 8 %.
- The cards other than the 3090 were rented, in different computers. When the experts of NemoChonk do not all fit on the card, a slow bus costs a lot: the 5070 Ti fell to 132 / 143 / 1,845 at 14 GB/s.
- These figures were taken shortly before the last fixes of the published engine.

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

## More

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
