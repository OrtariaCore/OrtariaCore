# Serving Models

[README](../README.md) | [Client setup](CLIENTS.md)

## Start locally

```sh
./ds4-server --ctx 32768
```

The default address is `http://127.0.0.1:8000`. Use `--host 0.0.0.0` to listen
on other interfaces. Restrict access to trusted clients; for an Internet-facing
deployment, put authentication and TLS in front of the server.

`--cors` enables browser cross-origin headers. It does not change the listening
address or provide access control.

The selected build chooses the backend. Pass `-m FILE` for an explicit model.
Use `--chdir /path/to/ds4` when starting outside the project directory so
relative runtime files such as Metal kernels can be found.

## APIs

| Endpoint | Use |
| --- | --- |
| `GET /v1/models` | Loaded model information |
| `POST /v1/chat/completions` | OpenAI-style chat |
| `POST /v1/responses` | Responses-style requests and continuations |
| `POST /v1/completions` | Text completions |
| `POST /v1/messages` | Anthropic-style messages |

The Flash and PRO names accepted by the model endpoints are compatibility
aliases, not separate loaded models. The GGUF passed at startup selects the model.

`GET /v1/models` and `GET /v1/models/{id}` include `architecture.input_modalities` and `architecture.output_modalities`. Input modalities are `["text", "image"]` when the loaded engine has vision enabled, otherwise `["text"]`; output modalities are always `["text"]`. Compatibility aliases report the same loaded-engine capabilities.

```sh
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4-flash","messages":[{"role":"user","content":"Explain Redis streams."}],"stream":true}'
```

Chat, Responses, and Anthropic support tools and SSE streaming. Reasoning is
returned separately from visible text in each API's native form. Standard
sampling and output-budget fields are supported; explicit request parameters
take precedence over defaults.

The default sampling settings are temperature 1, top-p 1, and min-p 0.05.
For DeepSeek, thinking is on by default. `reasoning_effort=max` selects Think
Max only with sufficient context; otherwise it falls back to normal thinking.
`xhigh` maps to normal thinking, not Think Max. Use `think:false`, a disabled
thinking object, or a non-thinking model alias for direct answers.

## Limits

A request above 64 KiB is counted before its body is allocated. `--request-memory-mb N` (default 1024) is the RAM for
all of them: half to hold their bodies, half to prepare them, one at a time. A body can have N/20 MiB (N/16 with
images), and 32 MiB at most (64 with images). A document of 225,000 tokens is about 1 MB.

| Answer | When |
| --- | --- |
| 413 | This request is too large, or has too many values |
| 503 | Too many at once: 64 requests (48 large ones), the RAM above, or 512 connections; try again later |
| 408 | Nothing came for 10 seconds, or the whole request took more than 60 |
| 400 | A run of more than 32,768 letters, blanks or signs without a break: the tokenizer would take hours |

Smaller requests do not wait for the large ones. Muse Glimmer has its own limits.

## When the RAM is short

NemoChonk, Qwen4 (packed files) and Muse Glimmer count the free RAM before they take any, and again every 50 ms while they
load, for other programs take some too. They leave 512 MiB to the machine and 256 MiB to their control group (`MEMCAP`, a
container). When less than half of that would be left at the end, they give up what is only there for speed:

| Model | Given up, in this order |
| --- | --- |
| NemoChonk | second copies of the experts, states of the prompts kept in RAM, then the embeddings are read from the file |
| Qwen4 | the n-gram table is read from the disk, the second copies of the experts |
| Muse Glimmer | nothing: all it keeps in RAM is needed |

The answers stay the same, only slower. If that is not enough, the server frees everything and exits with code 1, after a
sentence for you and one line for programs, on stderr:

```
ds4-error: {"code":"ram_short","model":"NemoChonk","stage":"loading","limit":"machine","needed_mib":22678,"available_mib":22369,"missing_mib":309}
```

| Field | Values |
| --- | --- |
| `code` | `ram_short`: not enough RAM. `ram_pin_failed`: the RAM is there, but the driver refuses to pin it (NemoChonk) |
| `stage` | `start`: nothing was taken yet. `loading`, `embeddings`: other programs took RAM meanwhile |
| `limit` | `machine`: close programs. `group`: raise `MEMCAP`, or the limit of the container |
| `missing_mib` | MiB to free before the next try |

The count stops once the model is loaded. Windows follows the same rules, and has not been tried with a real card.

## Multiple sessions

```sh
./ds4-server --ctx 4096 --batched-session 4
```

Without `--batched-session`, there is one resident session. With it, the server
preallocates independent KV states and queues requests when all slots are busy.
Choose context and slot count together: a context that fits once may not fit
four times. Idle slots can be cached before reuse; active requests are not evicted.

Where the model supports it, the slots share one prefill workspace instead of
each keeping its own, so an extra slot costs only its caches. That matters most
for Qwen3.8 Flash Next, whose transients are sized by the prefill chunk rather
than by the context: at the default chunk they run to several GiB per session.
The startup line reports both figures.

| Backend/model | Decode execution |
| --- | --- |
| Metal, resident Flash | Native shared-expert/QKV batching where supported |
| Metal, resident V4.1 Flash | Native decoding for 2-8 sessions |
| Metal RDMA TP, V4.1 Flash | Native decoding for 3-8 sessions; ordered fallback for two |
| Metal SSD streaming, V4.1 Flash | Ordered fallback |
| Metal, GLM 5.2 | Ordered fallback |
| Metal, GLM 5.3 | Native batching through 2051 visible tokens; ordered fallback afterward |
| Metal, Qwen3.8 Flash Next with resident weights | Native batching of the shared work; recurrent state, caches and PLE history stay per session |
| CUDA, supported multi-GPU Flash TP layout | Native grouped decode and mixed prefill/decode |
| Metal, Qwen3.8 Flash Next with SSD expert streaming | Ordered fallback with per-session streaming workspaces |
| Single-GPU CUDA, including Spark | Ordered fallback |

Fallback executes the rows separately. It provides concurrency and scheduling
fairness, not the aggregate speedup of native batching. Native grouping may
change floating-point reduction order slightly. V4.1 sessions containing images
use the ordered fallback.

Long prefills yield to active decoders in bounded intervals, normally 128
tokens. `--mixed-prefill-quantum N` changes that interval for testing. While
nothing is decoding, a V4.1 slot prefills in the engine's own chunk.
Session-batched serving uses ordinary target decoding, except Qwen3.8 on
Metal, where `--mtp` also batches speculative decoding with resident weights
and uses ordered speculative cycles with SSD expert streaming. Its
`--mtp-exact-sampling` mode uses ordinary batches for nonzero-temperature
requests. Other models do not use MTP/DSpark while session batching is active.
For the eight-L40S example, see [CUDA GPUs](CUDA_MULTI_GPU.md#serve-multiple-users).

## Images

For Qwen4-35B-A3B, start `ds4-server` with either the Q4 or the BF16 GGUF.
The server loads the built-in encoder at startup. For models with a
separate encoder, pass the matching `--vision FILE` as described in the
[model guide](MODELS.md#vision).

OpenAI chat and Responses accept inline PNG/JPEG data URIs. Anthropic accepts
base64 image sources. Remote URLs and server-side file paths are rejected.
Image blocks preserve their order in the request. The limit is 256 images, and
an HTTP body of 64 MiB or a sixteenth of `--request-memory-mb`, whichever is
smaller: 16 MiB with 256, about 12 MB of image files once written in base64.

Without `--batched-session`, an image is read between two answers: it waits for
the one being written. The server keeps the last images it has read, so the next
question of a conversation does not read them again. The client still sends them
with the history, as the API wants; without them it is another conversation.

## Disk KV cache

Disk caching saves useful prefixes across slot reuse and server restarts:

```sh
./ds4-server --ctx 100000 \
  --kv-disk-dir /tmp/ds4-kv --kv-disk-space-mb 8192
```

Clients can resend complete conversation histories. The server first tries
the live token prefix, then compatible rendered-text prefixes from disk, and
prefills the new suffix. With multiple slots, each slot has its own live state;
disk is the additional persistence layer, not the only way to retain sessions.

TP cache loading rebuilds the saved token prefix on both ranks. It is not an
instantaneous restoration of both GPUs. Pipeline loading redistributes the
saved layer state over its route.

Defaults are intended to avoid saving fragile token boundaries. For unusual
workloads, the controls are `--kv-cache-min-tokens`,
`--kv-cache-cold-max-tokens`, `--kv-cache-continued-interval-tokens`,
`--kv-cache-boundary-trim-tokens`, and `--kv-cache-boundary-align-tokens`.
Check `./ds4-server --help` for their defaults.

Quantization variants may share compatible prefixes. Add
`--kv-cache-reject-different-quant` for same-quant reuse only.

Mistral 5 checkpoints also carry a fingerprint of their weights, draft included,
which is always checked: one of another model, or without a fingerprint, is
ignored with a message, its file is kept, and the prompt is read again.

The live conversation is also saved when the server stops (`SIGTERM` or Ctrl-C),
so the next start goes on from there. Prompts under 512 tokens, 4,096 with
Glimmer, are read again instead, and so are conversations with images on Qwen4
and Mistral 5.

Cache files contain prompt text and model state. They are readable by their
owner only, and files left by an older version are made so at the start.

A request with `"ephemeral": true` leaves nothing on the disk: no cache file, not
even at the stop, and no `--trace` entry. The four APIs take the field, and
Glimmer in chat completions. It covers the whole conversation the request sends,
so put it in every request of that conversation. It may still read a file
written before, and the live state stays in memory until another conversation
takes its place.

`GET /v1/kv-cache` tells what the cache takes, and `DELETE /v1/kv-cache` erases it
while the server runs:

```sh
curl -X DELETE http://127.0.0.1:8000/v1/kv-cache
# {"object":"kv_cache","enabled":true,"deleted":true,"files":3,"bytes":412000000,"limit_bytes":8589934592}
```

The answer to `DELETE` counts what it erased. `deleted` is false when a file
could not be.

What is live at that moment is not written afterwards either, unless its
conversation goes on. Files are deleted, not overwritten: use an encrypted disk
if someone may read the drive itself. A web page of another origin cannot call
`DELETE`, even with `--cors`.

## Tool history and debugging

For DeepSeek, the server preserves sampled DSML tool blocks and assigns
unguessable tool IDs. Replaying those IDs avoids retokenizing a differently
formatted JSON history. The bounded replay map can be stored in cache files.
When exact replay is unavailable, canonical rendering may require rebuilding
part of the prefix.

`--tool-memory-max-ids` bounds this map.
`--disable-exact-dsml-tool-replay` disables it for diagnostic comparisons.
Use `--trace /tmp/ds4-trace.txt` to record prompt rendering, cache decisions,
generated text, and tool-parser events. Traces can contain sensitive content.

Cache formats are implementation details. The current header and extension
definitions are in [ds4_kvstore.h](../ds4_kvstore.h) and
[ds4_kvstore.c](../ds4_kvstore.c); model-specific payload handling is in
[ds4.c](../ds4.c).
