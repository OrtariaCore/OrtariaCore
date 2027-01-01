# Speculative Decoding

[README](../README.md)

Speculation proposes future tokens with a smaller draft block, then checks
them with the main model. An accepted prefix advances generation by several
tokens in one verification pass. It does not accelerate prefill.

It is opt-in. Gains depend on the prompt, model, backend, and context length;
poor acceptance can make it slower. Measure your workload rather than assuming
that a draft model always helps.

## DeepSeek Flash: DSpark

DSpark is a separate support GGUF, not a standalone language model. It proposes
up to five future tokens. Match its checkpoint to the main model:

| Main checkpoint | Download | Support file |
| --- | --- | --- |
| Flash 0731 | `ds4f-dspark` | `gguf/DeepSeek-V4-Flash-DSpark-support-0731.gguf` |
| Flash Vision Experimental | `ds4f-vision-dspark` | `gguf/DeepSeek-V4-Flash-Vision-Exp-DSpark-support.gguf` |

For the 0731 Q2 model:

```sh
./download_model.sh ds4f-q2
./download_model.sh ds4f-dspark
./ds4 --dspark --mtp-model gguf/DeepSeek-V4-Flash-DSpark-support-0731.gguf
```

For Vision Experimental, substitute its matching main model and support file.
Do not mix the two checkpoints. DSpark is not supported for PRO.
The same flags work in `ds4-agent` and non-batched `ds4-server` requests.

The support file adds about 5.6 GiB of weights plus runtime state. The main
model must be resident; external DSpark is not supported with SSD streaming.
DSpark replaces the legacy one-stage MTP drafter for that run; the two are
not stacked.

Resident M5 paths batch supported verifier expert rows, including two-Mac TP.
On DGX Spark, resident Flash 0731 Q2 and two-Spark MXFP4 also batch the seed
with longer drafts and use small-batch Q8 and expert kernels. No extra flags
are needed.
Single-Spark Q2 uses a confidence-pruning threshold of 0.4. Two-Spark
Flash 0731 Q2 and MXFP4 leave confidence pruning off and split the drafter
over RDMA when both peers load its support file. `--dspark-confidence`
overrides the threshold. Exact sampling keeps its default threshold of 0.8.
The scheduler can back off when drafting is unproductive. Defaults select the
fast paths; diagnostic environment variables are not needed for normal use.
Recorded comparisons are in [the QA guide](../QA_BEFORE_RELEASES.md).

For the tested Strix Halo coding configuration, use `--dspark --dspark-confidence 0.7` with the default five-token draft cap and scheduler. Client sampling is temperature `1.0`, `top_p=0.95`, `min_p=0`, and `top_k=0`; high reasoning was also checked on coding and tool-use requests. This uses opportunistic sampling as described below; exact-mode throughput is not qualified by these measurements. `--mtp-draft` controls legacy autoregressive MTP, not the DSpark draft width.

## DeepSeek V4.1 Flash: DSpark

V4.1 has its own 8.04 GiB support GGUF. It retains the native MXFP4 experts
and uses a different draft graph from V4 Flash. Do not interchange the files.
See [conversion](../gguf-tools/README.md#convert-v41-dspark) to build it.

```sh
./ds4 -m gguf/DeepSeek-V4.1-Flash-1214-IQ2_XXS-Q2_K-imatrix.gguf \
  --ssd-streaming --dspark \
  --mtp-model gguf/DeepSeek-V4.1-Flash-DSpark.gguf
```

The same options work with `ds4-agent` and `ds4-server`. Metal, CUDA and ROCm
support single-host execution, with either resident target weights or SSD
streaming. The drafter stays resident, so leave another 8 GiB for it.
Two-host tensor parallelism works on Metal and CUDA: add the same `--dspark
--mtp-model FILE` options to both the coordinator and worker. Each peer keeps
the drafter resident; the target and its verification run across both GPUs.

Up to five drafts are checked together. The sampling choices below apply;
`--mtp-exact-sampling` uses sampled proposals and the full acceptance/correction
rule for V4.1. Restored sessions warm the draft window with 128 ordinary tokens
before speculation resumes. Measure speed on your prompts: acceptance and SSD
cache size both matter. V4.1 DSpark can still be slower than ordinary decoding,
including in TP mode.

## GLM: built-in MTP

GLM's draft block is already in its main GGUF:

```sh
./ds4 -m gguf/GLM-5.3-Flash-Q2.gguf --mtp
```

`--mtp-timing` also enables it and prints acceptance and timing counters.
The current GLM cycle commits up to two tokens. No external support file is
needed, and ordinary decode remains the default.

## Qwen4-35B-A3B

The main GGUF includes the predictor. Add `--mtp` to use it on Metal,
CUDA or ROCm.

```sh
./ds4 -m gguf/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf --mtp
```

Qwen4-35B automatically uses exact sampling at non-zero temperature. The
predictor usually looks at the first 98,304 vocabulary entries, saving
about 600 MB of memory traffic per draft. The main model still considers
every token. The [Qwen4 guide](QWEN4_35B.md#generation-with-mtp) explains
how this adapts to the text and how to measure the difference.

## Drafts from the text itself

When the last tokens already appear in the question or the answer, what followed
them there is proposed again. It takes no second model and no GPU memory, and
helps when an answer repeats its question: a corrected text, edited code.

| Model | Default | Setting | Correcting 600 words | Chat |
|---|---|---|---:|---:|
| Qwen4-35B, with its predictor | on | `DS4_QWEN4_SUFFIX=0` turns it off | +21 % | +0.2 % |
| Mistral 5, with `--mtp` | on at temperature 0 | `DS4_M5_LOOKUP=1` always, `0` never | +19 % | +0.5 % |
| Glimmer, with its draft model | off | `DS4_GLIMMER_LOOKUP=1` turns it on | +11 % | -0.5 % |

Tokens per second on an RTX 3090 at temperature 0, median of four runs, three
chat questions. The chat figures are within the noise of the measure, except for
Glimmer. The text was the same with and without for Qwen4 and Mistral 5. It was
not for Glimmer, where another shape of the draft tree rounds differently: two
of its four texts changed.

### Glimmer: a whole passage at a time

`DS4_GLIMMER_COPY=1` is another way, for answers that give a long passage back, such as a
file with a few changes. It is off by default and needs the draft model. When at least the
last 16 tokens were already in the text, the draft is skipped and the 31 tokens that
followed them there are checked at once, in one line of 32 rows. Each token is still drawn
by the whole model from its own row, with the noise of its number in the answer, so a wrong
guess costs time and nothing else. A line that gives fewer than 14 tokens doubles the
length asked for, up to 96; one that gives 20 or more brings it back to 16. An answer with
a guide (JSON, tools) never uses it. Penalties are refused by this server anyway. It does
not exist on Radeon cards. The reply then counts `copied_passes` and `copied_tokens` in
`timings`.

Measured on an RTX 3090 (350 W) with the 16 GB file and its draft model: option off and on,
two runs of each, same seeds. Eight files of 900 to 2400 tokens to give back with a few
changes, four texts and four new programs; tokens per second, medians.

| | Temperature | Off | On | Median of the ratios (worst to best) | Answers that changed |
|---|---|---|---|---|---|
| Files given back | 0 | 525 | 683 | +36 % (+18 to +130) | 4 of 8 |
| Files given back | 1, `top_p` 0.95 | 505 | 665 | +32 % (+10 to +149) | 2 of 8 |
| Texts | 0 and 1 | 113 and 104 | 105 and 104 | -0.2 % | 1 of 8 |
| New programs | 0 and 1 | 183 and 195 | 182 and 195 | -0.1 % | 0 of 8 |

The 105 comes from the one text that changed: its new answer is slower to guess. Power and
memory were the same. It stays off because of the last column: the rule written
before the measure wanted no answer to change, and 7 of 32 did. With the option off, the 32
answers are those of version 1.2.1, token for token.

Why they change: the whole model still chooses each token, but its scores carry a rounding
that depends on how the text was cut into passes. Tokens of the same pass sit in the cache
at the place of their row, and those of earlier passes at the place of their position, so
the sums are made in another order, and the rounded cache makes the difference larger. On
the card, a line of 32 rows gives the same scores, bit for bit, as a pass of 24 rows that
starts at the same token. The same tokens one row further in a tree, which is what
`DS4_GLIMMER_LOOKUP` does, or a pass that starts eight tokens later, move them by up to 2.4,
and where two tokens are nearly equal the other one wins. The line avoids the first cause
and not the second: it takes more tokens at a time, so the passes that follow start
elsewhere. An answer in which nothing was copied did not change.

The search for the passage and the lengths asked for come from Ember (MIT License,
`licenses/ember-MIT.txt`).

## Qwen3.8: built-in MTP

Both Qwen3.8 downloads include MTP and native BF16 n-grams in the main GGUF.

```sh
./download_model.sh qwen38-q4k
./ds4 --mtp
```

Ordinary decode uses the same file with `--mtp` omitted. For non-zero
temperature, add `--mtp-exact-sampling` to preserve the target sampling
distribution. See [Qwen setup](QWEN38_FLASH_NEXT.md) for Metal and CUDA.

For the Q2 model with Metal SSD streaming:

```sh
./ds4 --metal -m gguf/Qwen3.8-Flash-Next-Q2.gguf \
  --ssd-streaming --ctx 4096 --prefill-chunk 128 \
  --mtp-timing --temp 0 --nothink -n 100 \
  -p "narrami la storia di roma"
```

`--mtp-timing` enables MTP and reports verification cycles and first-draft
acceptance. Measure generation throughput against the same command without
that option: speculative decoding can lose time when too few proposals are
accepted, especially when loading the predictor's experts from SSD.

Qwen's [official model configuration](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/config.json)
contains one MTP layer with no dedicated token embeddings. The same layer
can be called repeatedly to propose multiple tokens; the number of MTP
layers is not the draft length. The
[official blog](https://www.alibabacloud.com/blog/qwen3-8-flash-next-a-new-architecture-towardsultimate-cost-efficiency_603501)
describes training this module over multiple steps and using QSA in it.
These weights are already included in the GGUF; no separate draft model is
needed.

With SSD streaming, prompt prefill prepares the predictor's K/V and indexer
cache from the trunk hidden states and the next prompt token by default. It skips the predictor's
attention output, MoE and vocabulary head, so this preparation does not
stream predictor experts from SSD. The final hidden row is retained until
the actual next token is known. Snapshot restore and speculative rollback
retain that row too. This costs 40 KiB per row for this model, at most
160 KiB including the three verifier snapshots. Qwen payload version 3
stores the initialized prefix and retained row. Version 2 checkpoints and
plain checkpoints restore their target state directly. When MTP is enabled
without a saved predictor tail, the engine replays the saved tokens once
before continuing. With resident weights, prefill skips historical predictor
projections and initializes those cache rows to zero. MTP and target
verification remain enabled. Preparing the full history can improve draft
acceptance for long generations. Use `DS4_QWEN4_MTP_PREFILL=on` to enable
it for resident weights too. [Qwen MTP settings](QWEN38_FLASH_NEXT.md)

The cycle drafts one token ahead by default and engages a **second, chained
draft** (one extra nextn-layer step conditioned on the predictor's own
stream, verified in a 3-row pass) while recent first-draft acceptance is
perfect, disengaging after repeated second-draft rejections.
`DS4_QWEN4_MTP_DEPTH=2` or `=3` fixes the depth;
`0` (default) is the adaptive policy.

## Sampling and reproducibility

At temperature zero, accepted drafts must match the target's greedy
continuation. At non-zero temperature, the default mode is opportunistic:
ordinary tokens use the requested sampling settings, but matching greedy
drafts are accepted directly. Sampling resumes when the proposed suffix does
not match. This is deliberately more deterministic than ordinary sampling.

Use `--mtp-exact-sampling` to preserve the ordinary target sampling
distribution. Greedy proposals are accepted with their target probability;
sampled proposals use the target-to-draft probability ratio. Rejections sample
from the remaining target probability mass.

When a verified block crosses a tool sampling-mode boundary (for example
entering tool-call syntax during server decoding), the server rewinds to the
block start and re-evaluates the boundary token so the next sample uses the
new mode. Under exact sampling that rewind restores a pre-verify snapshot of
the recurrent state instead of resetting the graph, so long retained
contexts are not replayed at every boundary.

Accepted tokens keep the state produced by the batched verifier. Floating-point
reduction order can differ from one-token decode, so long greedy continuations
need not be byte-identical. For DeepSeek comparisons against the ordinary
target-only path, use `--quality` or `--dspark-strict`; these disable the
speculative acceptance path. They do not promise identical output across
different hardware or execution configurations.

Session-batched serving uses ordinary target decoding instead of combining
DSpark/MTP with the session batch. See [serving](SERVER.md#multiple-sessions).
