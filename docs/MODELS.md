# Models and Vision

[README](../README.md) | [Getting started](../README.md#start-here)

DwarfStar is not a general GGUF runner. Use the download targets below: other
GGUFs may have unsupported tensor layouts, metadata, or quantization mixes.
Run `./download_model.sh --help` for filenames and all available targets.

Main-model downloads update `ds4flash.gguf`. Encoders, draft models, packaged
FP8 weights, and split PRO pieces do not. Pass `-m FILE` to avoid depending on
which model was downloaded last.

Some downloads require the Hugging Face CLI; the script prints installation
instructions when needed. Authentication is optional for public weights;
your cached Hugging Face token or `HF_TOKEN` is used when present.

## DeepSeek V4

| Target | Use |
| --- | --- |
| `ds4f-q2` | Flash 0731, about 81 GiB; starting point for 96/128 GB systems |
| `ds4f-q2-q4` | Mostly Q2, with the last six routed-expert layers at Q4; needs more memory |
| `ds4f-q4` | Flash 0731 Q4; larger-memory or distributed systems |
| `ds4f-mxfp4` | Native MXFP4 routed experts; larger-memory or distributed systems |
| `pro-q2-imatrix` | PRO 0813; 512 GB resident target, or SSD streaming |
| `pro-q4-split` | Both PRO Q4 pieces for pipeline execution |

```sh
./download_model.sh ds4f-q2
./ds4
```

The Flash Q2 recipe spends most of its compression on routed experts:
IQ2_XXS gate/up and Q2_K down. Other components use higher precision, including
Q8 projections, shared experts and output, plus F16/F32 tensors. They are not
all untouched source weights. The imatrix guides the routed quantization.

The MXFP4 recipe preserves DeepSeek's released MXFP4 routed experts without
requantizing them. Metal and CUDA support it. Blackwell uses native FP4 matrix
instructions and FP4 activations for batched expert work; CUDA decode and
other CUDA architectures use Q8 activations. ROCm also has a resident MXFP4
path, including pipeline execution for models too large for one host.

To build weights rather than download them, see [GGUF tools](../gguf-tools/README.md).

## DeepSeek V4.1 Flash

V4.1 Flash text and vision inference work on Metal. CUDA supports text with
Q2 SSD streaming on one Spark or resident shards across two Sparks. ROCm
supports single-host text inference with SSD streaming. It needs its own
GGUF, tokenizer and inference graph; V4 Flash weights and DSpark support files
are not interchangeable with it.

| Target | File size | Main weights |
| --- | ---: | ---: |
| `ds41f-q2` | 341 GiB | 152 GiB |
| `ds41f-q4` | 483 GiB | 294 GiB |
| `ds41f-mxfp4` | 467 GiB | 278 GiB |

Q2 and Q4 use imatrix-calibrated routed experts; MXFP4 uses OCP MXFP4 routed
experts with higher-precision attention, shared experts and output weights.
All include 189 GiB of Engram tables. Engram rows are read directly from the
file as needed in every mode, never loaded as a resident table. Keep the GGUF
on a fast local SSD.

On one 128 GB Mac, use SSD streaming. Leave the expert cache budget automatic:

```sh
./download_model.sh ds41f-q2
./ds4 -m gguf/DeepSeek-V4.1-Flash-1214-IQ2_XXS-Q2_K-imatrix.gguf \
  --ssd-streaming --ctx 32768
```

Use `ds4-agent` or `ds4-server` with the same model and memory options.
On a DGX Spark, add `--cuda`; see the [Spark guide](DGX_SPARK.md#deepseek-v41-flash).
`--think-level 25` sets reasoning effort explicitly; the range is 1 to 100,
with 0 disabling thinking. `/think 25` changes it in the CLI or native agent.
`--think` selects 75 and `--think-max` selects 100.

For two 128 GB Macs or Sparks, follow the [TP/RDMA setup](DISTRIBUTED.md), passing this
GGUF with `-m` on both ranks and omitting `--ssd-streaming`. Each rank holds
about 81 GiB of main weights, plus context and runtime buffers. Both machines
need the complete GGUF on disk. A 256 GB or larger Mac can instead hold all
main weights; full residency has been tested on an M3 Ultra with 512 GB.

Q4 needs SSD streaming on smaller Macs, or a 512 GB Mac for full residency.
It does not fit resident TP across two 128 GB Macs. Download it with
`./download_model.sh ds41f-q4` and select `gguf/DeepSeek-V4.1-Flash-Q4.gguf`.
The download comes in two parts; the script joins and verifies them automatically.
Allow another 37 GiB of free disk space while joining. Rerun the command to resume an
interrupted download or join.

Use the same script for MXFP4.

```sh
./download_model.sh ds41f-mxfp4
```

The target downloads all nine standard GGUF shards, verifies each size and
SHA-256, and merges them into `gguf/DeepSeek-V4.1-Flash-1214-MXFP4-experts.gguf`.
DwarfStar's V4.1 loader needs this single file with page-aligned Engram tables;
the script restores the original 16 KiB alignment and verifies the original
whole-file checksum before updating `ds4flash.gguf`. The shard files are kept,
so allow about **935 GiB** for shards plus the merged output. Free space is
checked before downloading. Rerun the same command to resume downloads or an
interrupted merge; existing files and the previous default model are preserved
if verification fails. Q2 and MXFP4 use the 1214 checkpoint. Q4 is unchanged.

Large SSD prefills process layers in wide batches. Metal overlaps computation
with the next layer's reads; CUDA stages experts into its bounded device cache.
Short appends keep using the expert cache.
Resident and TP inference also batch continued prefills automatically.

For concurrent serving, see [session batching](SERVER.md#multiple-sessions).
Each slot needs its own context memory; start with `--ctx 4096` before
increasing both context and slot count. CUDA Q2 SSD mode batches up to eight
decode rows; CUDA network TP currently serves sessions in order.
[DSpark](SPECULATIVE_DECODING.md#deepseek-v41-flash-dspark) uses a
separate V4.1 support GGUF and currently requires one host. Pipeline execution
is not implemented for V4.1; vision requires Metal.

Scalar, batched and tensor-parallel execution are not numerically identical.
Q4 batched prefill shows a small probability-score loss on the short official
continuation test, with unchanged overall top-token agreement. See the
[QA results](../QA_BEFORE_RELEASES.md#17-deepseek-v41-flash) for details
and remaining differences.

For images on Metal, pick the encoder by the date in the language GGUF's
filename. Q2 and MXFP4 from the same release use the same 0.90 GiB encoder.
If you already have the language GGUF, you only need to download the encoder.

| Language GGUF | Download command | File to pass with `--vision` |
| --- | --- | --- |
| 1214 Q2 or MXFP4 | `./download_model.sh ds41f-vision` | `gguf/DeepSeek-V4.1-Flash-1214-Vision.gguf` |
| 1017 Q2 or MXFP4 | `./download_model.sh ds41f-vision-1017` | `gguf/DeepSeek-V4.1-Flash-1017-Vision.gguf` |
| Original release, including Q4 | `./download_model.sh ds41f-vision-original` | `gguf/DeepSeek-V4.1-Flash-Vision.gguf` |

For example, with the current Q2 download, run

```sh
./download_model.sh ds41f-vision
./ds4-agent -m gguf/DeepSeek-V4.1-Flash-1214-IQ2_XXS-Q2_K-imatrix.gguf \
  --ssd-streaming --vision gguf/DeepSeek-V4.1-Flash-1214-Vision.gguf
```

Vision works with SSD streaming, full residency and two-Mac TP. Pass the encoder
on both TP ranks. Use `/read image.png` in `ds4`, `view_image` in `ds4-agent`,
or the [server image API](SERVER.md#images). V4 Flash vision encoders do not
work with V4.1. See [conversion](../gguf-tools/README.md#convert-deepseek-v41-flash)
to build the GGUFs from safetensors.

## Qwen3.8 Flash Next

`./download_model.sh qwen38-q2` downloads one **137.10 GiB** GGUF: 41.73 GiB
of main/MTP weights and 95.37 GiB of original BF16 n-grams kept on disk.
Its gate/up experts use IQ2_XXS; down experts use Q2_K with 640 logical inputs
padded to 768 in the weight file. It replaces the larger MXFP4-down IQ2 release.
For 64 GB Macs, start at 8K context with a 1,024-token prefill chunk; runtime
allocations add to the main weights, but the n-gram table is not mapped or
preloaded. Keep the GGUF on a fast local SSD.
The larger `qwen38-q4k` target uses 165.11 GiB on disk and 69.74 GiB for
resident weights, before runtime buffers.
This model runs on Metal and single-GPU CUDA, including DGX Spark.
The script links `ds4flash.gguf` to the combined GGUF:

```sh
./ds4 --ctx 8192 --prefill-chunk 1024
```

Add `--mtp` for speculation; no second file is needed.
See [Qwen setup](QWEN38_FLASH_NEXT.md)
for memory, conversion, vision, and sampling details.

Vision uses a separate encoder. `./download_model.sh qwen38-vision` downloads
llama.cpp's Q8_0 mmproj from
[ggml-org/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/ggml-org/Qwen3.8-Flash-Next-GGUF);
pass it at runtime with `--vision`.

## Qwen4-35B-A3B

| Download | File size | Routed experts |
| --- | ---: | --- |
| `./download_model.sh qwen4-35b-q4k` | 61.70 GiB | Q4_K |
| `./download_model.sh qwen4-35b-bf16` | 105.91 GiB | BF16 (unquantized) |

Pick one, then run `./ds4`. Both files include the vision encoder, the MTP layer and the
38.15 GiB n-gram table. DwarfStar reads the table from disk by default.
See the [Qwen4 guide](QWEN4_35B.md) for memory use and quality checks.

## GLM 5.3 Flash

| Target | Approximate file size | Use |
| --- | ---: | --- |
| `glm53-q2` | 90 GiB | One 128 GB Mac or DGX Spark; ROCm also supported |
| `glm53-q4` | 178 GiB | Larger Mac, two 128 GB Macs, or SSD streaming |
| `glm53-fp8` | 305 GiB | Packaged native weights only; inference not implemented |

```sh
./download_model.sh glm53-q2
./ds4 -m gguf/GLM-5.3-Flash-Q2.gguf --ctx 32768
```

GLM 5.3 Flash has recurrent KDA layers, sparse DSA attention, hyper-connections,
and a built-in MTP block. The Q2 file uses imatrix-guided IQ2_XXS gate/up and
Q2_K down experts. Q4 is the higher-precision alternative.

Q2 is close enough to a 128 GB machine's memory budget that other workloads
and context size matter. Follow the [Metal](METAL.md), [Spark](DGX_SPARK.md),
or [Strix Halo](STRIX_HALO.md) starting configuration for your host.

Ordinary decode is the default. Enable the embedded draft block with `--mtp`:

```sh
./ds4-agent -m gguf/GLM-5.3-Flash-Q2.gguf --mtp --ctx 50000
```

No second model file is needed. See [sampling behavior](SPECULATIVE_DECODING.md)
before choosing between the default opportunistic mode and exact sampling.

## Full GLM 5.3 and GLM 5.2

Full GLM 5.3 Q2 is about 197 GiB. Use a sufficiently large machine or streaming:

```sh
./download_model.sh glm53-full-q2
./ds4 --ssd-streaming
```

GLM 5.2 downloads are `glm-antirez-iq2xxs`, `glm-antirez-q2`,
`glm-antirez-q4`, and the 11-shard `glm-unsloth-q4`. They are much larger
than GLM 5.3 Flash; choose memory capacity before choosing the quantization.

GLM runs on Metal, CUDA and ROCm. The routed paths include IQ2_XXS, Q2_K, and
Q4_K, with additional mixed layouts supported by the tested GGUFs. Two-Mac
ownership-aware TP accepts IQ2_XXS, Q2_K, and Q4_K gate/up layouts; this does
not mean every Q4 model fits two 128 GB machines. Use a tested artifact, not
an arbitrary combination of supported tensor types.

GLM uses graph-selected prefill chunks and does not accept `--prefill-chunk`
or an external `--mtp-model`. It currently requires `--power 100`.
Directional steering is supported for GLM 5.3, not GLM 5.2.

## Mistral 5 (NemoChonk Nano & Flash)

DwarfStar supports **Mistral 5 Nano (95B / 7B active)** and **Mistral 5 Flash
(422B / 24B active)** on Metal and CUDA, including hybrid Gated DeltaProduct +
NoPE MQA with DSA sparse indexing, Wide Residual (3 streams), Latent Shortcut
MoE with native MXFP4 routed experts, Multi-Token Prediction (`--mtp`),
Pixtral vision (`--vision`), SSD expert streaming (`--ssd-streaming`), and
2-rank tensor parallelism (`--tensor-parallel`).

Official Hugging Face checkpoints:

| Model | Hugging Face repo |
| --- | --- |
| Mistral 5 Nano (95B-A7B) | https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview |
| Mistral 5 Flash (422B-A24B) | https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview |

Convert a downloaded checkpoint to a `ds4` GGUF (`Q8_0` dense + `MXFP4` routed
experts, plus optional BF16 vision encoder):

```sh
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir ./NemoChonk-Nano-95B-A7B-Preview

# Language + MTP GGUF (~52 GiB for Nano, ~224 GiB for Flash)
python3 gguf-tools/mistral5_convert.py \
  --src ./NemoChonk-Nano-95B-A7B-Preview \
  --out gguf/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf \
  --quant q8_0 --expert-quant mxfp4

# Matching Pixtral vision encoder (~3.2 GiB)
python3 gguf-tools/mistral5_convert.py \
  --src ./NemoChonk-Nano-95B-A7B-Preview \
  --vision-out gguf/NemoChonk-Nano-95B-A7B-Preview-Vision-BF16.gguf
```

Run with CUDA or Metal (add `--mtp` for speculative decoding, `--vision` for
images, and `--ssd-streaming` on lower-RAM systems). Mistral 5 automatically
defaults to `min_p = 0.005` across `ds4`, `ds4-server`, `ds4-agent`, and
`ds4-eval` (override with `--min-p` or `"min_p"` in API requests):

```sh
./ds4 --cuda --mtp \
  -m gguf/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf \
  --vision gguf/NemoChonk-Nano-95B-A7B-Preview-Vision-BF16.gguf
```

## Muse Glimmer 1.5 30B

One 24 GB NVIDIA card, or [16 GB](#16-gb-cards) or [12 GB](#12-gb-cards) with smaller files, one request at a
time, through `ds4-server`. It has its own engine. For 24 GB it accepts two language
files, both `UD-Q4_K_XL`: the original and the [uncensored one](#uncensored-model)
below. The other two files are optional: the DFlash2 draft model makes writing faster,
the encoder adds images. The draft only guesses: every token is drawn by the language
model, from the probabilities the card computes with these files. Those carry the usual
rounding: the size of a pass or of a batch may change their last digits, and past 8,192
tokens the long attention approximates while reading (below). So the same seed can give
another text without the draft, on another card, or in another engine.
Where the files come from, their checksums and licenses are [below](#files-of-muse-glimmer),
and so are the [limits](#limits-of-muse-glimmer).

```sh
make -j4 cuda-rtx
./ds4-server -m Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
  --mtp-model dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf \
  --vision mmproj-Muse-Glimmer-1.5-30B-INT4.gguf
```

`make cuda-rtx` builds one `ds4-server` for GeForce RTX 3000, 4000 and 5000 cards
(`sm_86`, `sm_89` and `sm_120`) and any x86-64 processor with AVX2. It needs CUDA 13
or later; it was built here with CUDA 13.3, whose programs need driver 580 or later (to be
confirmed: only driver 610.43 has run them). The binary is 125 MB, the CUDA libraries it loads (`libcudart`,
`libcublas`, `libcublasLt`) come on top. It was measured on
six GeForce cards: see [the page of the model](https://github.com/OrtariaCore/Glimmer). With four jobs the build took 7 minutes
on a 12-core machine. For one kind of card, `make -j4 ds4-server CUDA_ARCH=sm_86`, `sm_89` or
`sm_120` is faster.

A card the binary has no code for is refused at the start, and so is a card with too
little free memory: the message gives what is needed and what is free. All the GPU memory
is taken by then, none is added later.

For this model the context defaults to its maximum, 1,048,576 tokens. That takes
21,018 MiB of GPU memory with the draft model, 22,634 MiB with the encoder too.
With `-c 131072` it is 17,378 and 18,994 MiB. Writing speed on short prompts is
the same either way.

`-c auto` (`CTX=auto` with the scripts) takes the largest of 1,048,576, 524,288, 262,144,
131,072, 65,536 and 32,768 tokens that fits in the GPU memory free at the start, for the
model, the draft model and the encoder you ask for: none of them is dropped or changed.
The server says which one it took, and `/v1/models` gives it as `context_length`. It
leaves 256 MiB free; `--vram-margin-mb N` (`VRAM_MARGIN_MB`) changes that. 256 is a
supposed value: it was not measured on a card that also runs a desktop. When 32,768 does
not fit, the server says how much is needed and how much is free, and stops. A
conversation longer than the context is refused with an error, never cut; one kept on
disk stays there and is picked up again once the context is large enough.
`-c auto:N` does the same with `N` tokens at most.

On Windows the free memory of the card moves while a model loads, and what no longer
fits goes to the RAM without an error: everything then runs, slowly. So the server looks
again once the model is loaded and every kernel has run. When less than the margin is left,
an automatic context is made shorter, by the same steps, and the server says from what
to what; when 32,768 tokens do not leave the margin either, it gives the figures and
stops. A context you asked for (`-c N`) is never changed: the server only warns. The
launcher for Windows passes `-c auto:N` when it picks the context itself, and there
`ds4-server` without `-c` does as with `-c auto`.
`DS4_GLIMMER_VRAM_RECHECK=1` does the same on Linux, `0` turns it off. This was tried on
Linux with another program taking the memory, not on Windows with a real card.

Reading slows down as the context fills, and so does writing. On an RTX 3090, one
document of 101,863 tokens took 38 seconds to read, then prose came at 79 tokens/s.
At 1,040,602 tokens it took 16 minutes 17 seconds, then 37 tokens/s. Past 8,192
tokens the attention of the global layers rounds keys and values to 8 bits while
reading, and each pass writes with 8, 16 or 24 rows, whichever pays most on an RTX 3090.
Other cards use the same choice, which may not be their fastest.
That attention is also shared out by the number of processors of the card, which changes how
its sums round: past 8,192 tokens the same seed can give another text on another card. The
splits of cards with 34 to 170 processors, simulated on the RTX 3090, were not measurably
further from an unrounded reference on the CPU than its own (one document, 1,024 rows).

With `--kv-disk-dir DIR` conversations of 4,096 tokens or more are kept on disk, and
a document is read once: the server picks it up again after another conversation, after
a restart, or when you go back to an earlier point. The million-token document above
comes back in 3 seconds, a 100,000-token one in under half a second. The files hold the
text of your conversations: they are in `DIR/glimmer`, readable by you only. They take
at most `--kv-disk-space-mb` (32,768 by default, the oldest go first), and 50 GB of the
disk are always left free. They work with the exact model files that wrote them;
damaged ones are deleted and the document is read again. Files written by an older
version of the format are deleted at the start. A file that cannot be read, or not
deleted, stays and counts in the limit. When the folder cannot be listed to the end, or
does not tell the size of a file, nothing is deleted: the server says so at the start,
then runs without this cache. A 100,000-token conversation takes
about 0.65 GB, a million-token one 4.5 GB.
A request with `"ephemeral": true` leaves nothing there, and `DELETE /v1/kv-cache` erases
all of it: see [Disk KV cache](SERVER.md#disk-kv-cache).

Images go through `/v1/chat/completions` as `image_url` parts holding a
`data:` PNG or JPEG. An image takes at most 1,024 tokens: larger ones are
scaled down first. Video is not supported.

One request is answered at a time and the others wait. What they hold in memory, images
included, is limited to 1 GiB: past it the server answers 503, and the client can try again.

`scripts/serve-glimmer.sh` starts the server with all three files. `MODELS` is
their directory; `PORT`, `HOST` and `CTX` change the port, address and context. It keeps
conversations in `~/.cache/ds4`: `KEEP` changes the folder, `KEEP=off` keeps nothing, and
`KEEP_MB` sets the most space they take.

### Uncensored model

`Muse-Glimmer-1.5-30B-CHiPS-Abliterated-UD-Q4_K_XL.gguf` runs with the same binary,
draft model and image encoder:

```sh
MODELS=/path/to/gguf PORT=8000 scripts/serve-glimmer-uncensored.sh
```

It has the same settings as `scripts/serve-glimmer.sh`, but the API reports
`muse-glimmer-uncensored` instead of `muse-glimmer` (`--model-name`). One server
holds one of the two models.

In this file, 13 tensors have eight scales per Q4_K block where the original has one.
They are read as they are, without requantization, by kernels of their own. On an RTX 3090 a decoding pass takes 0.4% longer than with
the original, long documents are read 0.6% slower, and GPU memory grows by 20 MiB.
The draft model was trained on the original and guesses a little less well in prose,
which came 2.9% slower over ten texts; code was not slower.

### 16 GB cards

Two language files with smaller weights, original and uncensored, run with the same
binary, draft model and image encoder:

- `Muse-Glimmer-1.5-30B-Ortaria-16GB.gguf`
- `Muse-Glimmer-1.5-30B-Uncensored-Ortaria-16GB.gguf`

```sh
MODELS=/path/to/gguf scripts/serve-glimmer-16gb.sh
MODELS=/path/to/gguf scripts/serve-glimmer-uncensored-16gb.sh
```

The feed-forward layers and the attention gates are in 3 bits (`IQ3_S`), the rest in
`Q4_K`. The context is 262,144 tokens by default, with images, guaranteed JSON and
conversations kept on disk. The most GPU memory seen was 15,302 MiB, everything
included, so nothing else should use the card. With `CTX=131072` it takes 520 MiB less.
A context too large for the card is refused at start; `CTX=auto` takes the largest that
fits: 65,536 tokens with 14,800 MiB free, for example. The embeddings and the image
encoder stay in RAM: the server uses about 5 GB of it.

Measured on an RTX 3090 with all but 15,360 MiB of its memory taken; it has not been
tried on a real 16 GB card, which may be slower or faster. Against the 24 GB files:

- writing is as fast, within the spread of the texts: 102 tokens/s in prose and 214 in
  code on short prompts, 80 and 157 after 100,000 tokens;
- reading is 16% slower: 100,000 tokens take 45 seconds instead of 37;
- an image takes about 60 ms more;
- the weights are less precise, and [not all the quality limits set for these files were
  met](#quality-of-the-16-gb-files).

### 12 GB cards

`Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf`, made by Ora Computing, runs with the same binary, draft
model and image encoder:

```sh
MODELS=/path/to/gguf scripts/serve-glimmer-12gb.sh
```

Its matrices mix nine formats, from `IQ1_S` to `Q5_K`, and are read as they are. All of the
language model and of the draft model is on the card; the token embeddings (`Q2_K`) and the image
encoder stay in RAM. The context is 65,536 tokens by default. A context too large for the
card is refused at start, with what it needs and what is free. `CTX=auto` leaves 256 MiB free and may
then take 32,768 tokens only; `VRAM_MARGIN_MB` changes that.

Measured on an RTX 3090 with all but 11,264 MiB of its memory taken, and the server held to
6 GiB of RAM without swap; **no real 12 GB card has been tried**, and most have fewer
processors and slower memory than an RTX 3090:

- GPU memory, everything included: 10,983 MiB with 65,536 tokens, 11,231 MiB with 128,000. So
  nothing else, not even a desktop, should use the card. 131,072 tokens miss by 7 MiB.
- RAM: 2.5 GiB for the server, images included.
- Writing: 81 tokens/s in prose and 191 in code on short prompts, 93 in prose after 61,653 tokens
  and 86 after 123,845 (temperature 1, medians of three seeds).
- Reading: 61,653 tokens in 35 seconds, 123,845 in 76 seconds. Three codes hidden in each of these
  two documents were all found.
- Images: 16 questions out of 16 answered right.

**The weights are much less precise than those of the 16 GB files**: see
[below](#quality-of-the-12-gb-file). With 16 GB of GPU memory, take the 16 GB files.

### Guaranteed JSON and tool calls

`/v1/chat/completions` enforces these. Tokens that would break the format are
removed before `top_k` and `top_p`, and the draft model stays in use:

- `response_format: {"type": "json_object"}`: the answer is one JSON object.
- `response_format` of type `json_schema` with `strict: true`: the answer follows
  the schema. Without `strict`, the schema is only shown to the model.
- Tools with `strict: true`: the arguments follow their schema.
- `tool_choice`: `required`, or a named function, which is then called once.

Reasoning stays free and counts in `max_tokens`. When an answer or a call is
enforced, at most one reasoning message comes before it. **When `finish_reason` is
`length`, the answer was cut and its JSON may be incomplete.** With `json_object`,
also ask for JSON in the prompt: the server does not add the request itself.

Supported keywords: `type`, `properties`, `required`, `additionalProperties`,
`items`, `minItems`, `maxItems`, `enum`, `const`, `anyOf`, and local `$ref` with
`$defs` or `definitions`. Annotations such as `description` are accepted. Anything
else, such as `pattern`, `format`, `minLength`, `minimum` or `oneOf`, gets an error
400 that names it. `$ref` and `anyOf` must stand alone in their schema.

The output is sometimes narrower than the schema:

- Keys come in the order of the schema, extra keys last.
- An object with `properties` takes extra keys only if `additionalProperties` is
  present and not `false`. The parameters of a strict tool take none.
- Integers have no decimal point or exponent. Numbers have at most 40 digits on
  each side of the point and 2 in the exponent.
- Values nest at most 64 levels deep. Whitespace is one space, or a line break and
  at most 40 characters of indentation.
- A text argument of a tool cannot hold `</atem:parameter>`.
- `stop` is refused with a guaranteed `response_format`: it would cut the JSON.

### Files of Muse Glimmer

The checksums are those of the files used here. For the five that are on Hugging Face,
they are the ones its API gives for the same names; the revision is the commit that added
the file, still the same on 26 December 2026, or for the Ora file the one it was taken from.

| File | Origin | Revision | Bytes |
| --- | --- | --- | ---: |
| `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` | [unsloth/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) | `66843ea6254594d1c9bcec8d82cf15e602ebf967` | 15,686,273,120 |
| `Muse-Glimmer-1.5-30B-CHiPS-Abliterated-UD-Q4_K_XL.gguf` | [Kujirachan/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-GGUF](https://huggingface.co/Kujirachan/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-GGUF) | `351691ffce11f43f36a3f8d876df2877cdca0c5a` | 15,686,273,120 |
| `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` | [unsloth/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) | `514d15474f9e5823270f01b2c45e83bb85a18b74` | 1,883,987,232 |
| `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` | [meta-models/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) | `bbc8a6ab0a85539b4c45ec3712d09414fd3b1726` | 1,664,293,760 |
| `Muse-Glimmer-1.5-30B-Ortaria-16GB.gguf` | made here | – | 14,783,441,184 |
| `Muse-Glimmer-1.5-30B-Uncensored-Ortaria-16GB.gguf` | made here | – | 14,783,441,184 |
| `Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf` | [oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF](https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF) | `58f7004c2a7fec4c466aa8ea4522209f01e1b626` | 8,878,685,888 |

```text
638bff03d01a73b9a6efb869f8044e629f42664e947d1fc41956cdc192d584fa  Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf
a88ad0ccadd5717d4ae8f3fb6bfa00ab637ff9685d4470f2c94cead00754d08c  Muse-Glimmer-1.5-30B-CHiPS-Abliterated-UD-Q4_K_XL.gguf
06617fd223cfaaa9ced6eb06d926a63e28b91f3ddfe9601de39933203f0e4be9  dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf
7b7ccaf0d05732d42c6c41add16616086cffdf426c7c55b9460db82429da2827  mmproj-Muse-Glimmer-1.5-30B-INT4.gguf
b768b93f83826465ca7c9e66e2b698c475ca94e80fee6910a7319b07d38cdd9c  Muse-Glimmer-1.5-30B-Ortaria-16GB.gguf
0f807ab41d4c653fc926d24b7fe4624f7c5ad2b7677a8b0908bf6bf0aa91a178  Muse-Glimmer-1.5-30B-Uncensored-Ortaria-16GB.gguf
4d89510f733a0d9ef08eda22157f7ac7df6e1fdd0c3c3186085c9bb68a6567f8  Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf
```

Saved as `SHA256SUMS` next to the files, that list is checked with
`sha256sum -c --ignore-missing SHA256SUMS`. To get the files for a 24 GB card:

```sh
hf download unsloth/Muse-Glimmer-1.5-30B-GGUF --local-dir models \
  Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf
hf download meta-models/Muse-Glimmer-1.5-30B-GGUF --local-dir models \
  mmproj-Muse-Glimmer-1.5-30B-INT4.gguf
```

All seven derive from Meta's weights, and the five repositories declare the Apache License
2.0. What was done to them:

| File | Transformations |
| --- | --- |
| `…-UD-Q4_K_XL.gguf` | Unsloth: Meta's weights converted to GGUF and quantized |
| `…-CHiPS-Abliterated-UD-Q4_K_XL.gguf` | Kujirachan: 13 tensors of the Unsloth file rewritten with CHiPS to remove most refusals; the other 718 are the same |
| `dflash-…-Q4_K_M.gguf` | Unsloth: Meta's DFlash2 draft model converted and quantized |
| `mmproj-…-INT4.gguf` | none by us or by a third party: the GGUF Meta publishes |
| `…-Ortaria-16GB.gguf` | here: the recipe below, from Meta's BF16 weights |
| `…-Uncensored-Ortaria-16GB.gguf` | here: the same recipe, after 13 tensors were replaced by Kujirachan's |
| `…-Ora-2.5bpw.gguf` | Ora Computing: Meta's weights converted to GGUF and quantized, a format chosen per tensor |

The recipe of the two 16 GB files:

1. [meta-models/Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B),
   revision `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`, converted to a BF16 GGUF with
   our branch of llama.cpp.
2. Uncensored file only: 13 tensors replaced by the BF16 ones of Kujirachan's
   `Muse-Glimmer-1.5-30B-CHiPS-Abliterated-BF16.gguf`: `attn_output.weight` of blocks 18, 19,
   21 to 27, 30 and 31, and `ffn_down.weight` of blocks 23 and 28.
3. An importance matrix computed here on 65,539 tokens of French, English, code and
   Italian, with no line in common with the text used to measure quality.
4. `llama-quantize --pure` to `IQ3_S`, with `Q4_K` for the query, key, value and output
   projections of the attention, for `ffn_down` of blocks 0, 1, 23, 28, 50 and 51, and for the
   output matrix. The embeddings stay in BF16. That is 215 tensors in `Q4_K`, 202 in
   `IQ3_S`, 313 in F32 and 1 in BF16.

The two files differ by those 13 tensors only.

### Quality of the 16 GB files

Compared with a `Q8_0` file made here from the same BF16 weights, one for each version, on
24 blocks of 2,048 tokens, with our build of llama.cpp. The limits were written before measuring. Figures that miss
them are in bold; the 24 GB files are there for comparison.

| | Perplexity ratio | Mean KL divergence | Median KL divergence | Same first choice |
| --- | ---: | ---: | ---: | ---: |
| Limit | ≤ 1.020 | ≤ 0.055 | ≤ 0.020 | ≥ 90% |
| Original, 24 GB | **1.036** | 0.0541 | 0.0151 | 91.7% |
| Original, 16 GB | **1.037** | **0.0566** | 0.0156 | 91.1% |
| Uncensored, 24 GB | **1.030** | **0.0662** | **0.0203** | 90.2% |
| Uncensored, 16 GB | **1.039** | **0.0693** | **0.0203** | 90.4% |

So the original 16 GB file misses two limits out of four, and the uncensored one three.

### Quality of the 12 GB file

The `Q8_0` files of the table above no longer exist, so these figures are not comparable with
it. Here the reference is the 24 GB file, itself quantized, on the same text:

| | Perplexity ratio | Mean KL divergence | Median KL divergence | Same first choice |
| --- | ---: | ---: | ---: | ---: |
| 12 GB, Ora 2.5 bits | 1.168 | 0.2403 | 0.0659 | 82.9% |
| Original, 16 GB | 1.002 | 0.0976 | 0.0292 | 88.8% |

Against the perplexity of the `Q8_0` file, noted at the time on the same text, the ratio is 1.209; it was
1.037 for the 16 GB file. In ten short questions in French, one answer had a word that does
not exist ("cueilliées").

### Limits of Muse Glimmer

- One request at a time; the others wait.
- **No authentication.** Anyone who reaches the port can use the model, and
  conversations kept on disk come back for the same text whoever sends it. The scripts
  listen on `127.0.0.1` only. To open the server to a network, keep it there and put a
  proxy with a password and TLS in front.
- Linux only.
- The figures of this page come from an RTX 3090. Real cards of 12, 16, 24 and 32 GB are on
  [the page of the model](https://github.com/OrtariaCore/Glimmer).
- The 16 GB files miss quality limits, as shown above, and the 12 GB file is further from the original.
- The uncensored files answer requests that the original refuses, harmful ones included.
  Whoever runs them answers for their use and for the safeguards around them.
- `make test-glimmer` passes. `make test-mistral5` fails in its GPU part (`Mistral 5 Metal
  first-token forward failed`), as it did before Glimmer was added; the CPU parts pass.
- ROCm test targets are broken: `make test-rocm` now asks for `nvcc`, because it builds the
  server with the CUDA engine of Glimmer. That engine does not run on AMD cards.

### Credits and licenses

- **Meta**: Muse Glimmer 1.5 30B, its draft model, image encoder and chat template. Apache
  License 2.0, with a [Usage Policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md)
  published next to the weights: read it before using or sharing the model, the
  uncensored files above all.
- **Unsloth**: the `UD-Q4_K_XL` file and the draft file. Apache License 2.0.
- **Ora Computing**: the `Ora-2.5bpw` file for 12 GB cards. Apache License 2.0, Copyright 2026 Ora
  Computing; its `LICENSE` and `NOTICE` come with the file.
- **Kujirachan**: the uncensored weights, made with [CHiPS](https://balaena01.github.io/chips-steering/).
  Apache License 2.0.
- **ggml and llama.cpp**: the GGUF format, the quantization formats and tools, the Unicode
  tables, and the kernels some of those in `cuda/glimmer/` come from.
  MIT, see [`licenses/llama.cpp-MIT.txt`](../licenses/llama.cpp-MIT.txt).
- **ds4** (DwarfStar), by Salvatore Sanfilippo and contributors: the project this engine
  was added to. MIT, see [`LICENSE`](../LICENSE).

The chat template is rewritten in C in `ds4_glimmer_text.c`, from Meta's
`chat_template.jinja`: Apache License 2.0, see
[`licenses/Apache-2.0.txt`](../licenses/Apache-2.0.txt). Meta, Unsloth, Kujirachan and Ora
Computing have not made or approved this engine or the 16 GB files.

## Vision

PNG and JPEG input works in the CLI, native agent, and HTTP server on Metal,
single-GPU CUDA, and ROCm. The encoder must match the model.
V4.1 Flash vision is currently Metal-only; its setup is [above](#deepseek-v41-flash).

### Qwen4-35B-A3B images

The [Q4 and BF16 downloads](#qwen4-35b-a3b) include the same BF16 encoder.
DwarfStar loads it at startup. Use `/read image.png` in the CLI or
`view_image` in the agent. The [server](SERVER.md#images) accepts images
with the same GGUF. You can omit `--vision` in all three cases.

The packed GSQ-RCO files need a separate encoder, and so does NemoChonk; their
launchers find it beside the model. See
[Qwen4](QWEN4_35B.md#with-the-packed-gsq-rco-files) and
[NemoChonk](NEMOCHONK.md#with-the-packed-files-iq2_s-and-iq2_xxs).

### DeepSeek Flash Vision Experimental

Vision Experimental is a different language checkpoint from Flash 0731.
The main download includes its encoder:

```sh
./download_model.sh ds4f-vision-q2
./ds4 --vision gguf/DeepSeek-V4-Flash-Vision-Encoder.gguf
```

Larger targets are `ds4f-vision-q2-q4` and `ds4f-vision-mxfp4`.
`ds4f-vision-encoder` downloads just the encoder when the language GGUF is
already present. Vision Experimental has its own [DSpark drafter](SPECULATIVE_DECODING.md).

### GLM 5.3 Flash

The text GGUF stays the same. Download and add the encoder explicitly:

```sh
./download_model.sh glm53-vision
./ds4 -m gguf/GLM-5.3-Flash-Q2.gguf \
  --vision gguf/GLM-5.3-Flash-Vision-Encoder.gguf
```

Use `/read image.png` in `ds4`, or start `ds4-agent` with the same `--vision`
argument to enable `view_image`. Agent sessions containing images cannot yet
be saved with `/save`.

For two-Mac TP, pass the same encoder on both ranks. The coordinator encodes
the image and sends the projected visual tokens to the worker.
For HTTP image formats and limits, see [serving](SERVER.md#images).

### Qwen3.8 Flash Next

The text GGUF stays the same. Download and add the encoder explicitly:

```sh
./download_model.sh qwen38-vision
./ds4 --mtp \
  --vision gguf/mmproj-Qwen3.8-Flash-Next-Q8_0.gguf
```

The encoder is llama.cpp's Q8_0 mmproj conversion of the model's Qwen3-VL
tower. Use `/read image.png` in `ds4` or `image_url` parts over HTTP; see
[Qwen setup](QWEN38_FLASH_NEXT.md) for image limits and resize behavior.
