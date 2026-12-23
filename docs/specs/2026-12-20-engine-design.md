# pocket-moe engine design

Status: approved on 2026-12-20. The owner approved the first version. Some details changed during the work.
On 2026-12-23, the engine changed to other weights of the same model. [ADR 7](../adr/0007-codebook-weights.md) replaces the text about Pack-of-Pups in this document, about the format of an expert, and about speculative decoding. [Measurements](../research/measurements.md) gives the results.

## 1. Intent

The owner has a Galaxy Z Fold 3 with a broken inner screen. A new screen costs too much.
pocket-moe turns this phone into a private model server for the owner's personal bot.

pocket-moe is one Rust binary that runs one model: Qwen4-35B-A3B. The first weights were [LoyalAI/Pack-of-Pups](https://huggingface.co/LoyalAI/Pack-of-Pups). The current weights are [off-grid-ai/qwen4-35b-a3b-phone](https://huggingface.co/off-grid-ai/qwen4-35b-a3b-phone).
The owner wants a small engine for this phone, not a general engine.

### Goals

- Run the published expert weights on the phone without a change of their values.
- Serve one user through an API that is compatible with OpenAI chat completions.
- Support streamed text, tool calls, and a thinking switch for each request.
- Give a fast first token when the bot sends the same system prompt again.
- Include a small chat page in the binary.

### Non-goals

- Other models, GGUF files, images, and audio.
- Parallel requests. The server puts a second request in a queue.
- GPU and NPU code in version 1.

### Failure conditions

- The output differs from the reference model more than section 8 permits.
- The engine needs llama.cpp, ggml, Python, or a Debian chroot on the phone.
- Android stops the process because the engine used too much memory.

## 2. Facts about the phone

All values come from the connected phone on 2026-12-20.

| Item | Value |
|---|---|
| Model and firmware | `SM-F926B`, `F926BXXSJJZH3`, Android 15, One UI 7 |
| Region code | `XSP` (Singapore) |
| CPU | 1 Cortex-X1, 3 Cortex-A78, 4 Cortex-A55 |
| CPU features | NEON, `asimddp` (SDOT), `fphp`. No `i8mm`, no SVE. |
| Memory | 11.6 million kB total, 5.3 million kB available with Android active |
| Free storage | 192 GB |
| Bootloader | Locked. `sys.oem_unlock_allowed` is 1. Knox warranty bit is 0. |

### Measured speed

Flash gives 1.04 GB/s for random expert reads. The 4 large cores scan 25.5 GB/s of 8-bit weights.
[Measurements](../research/measurements.md) has all values and their conditions.

## 3. Facts about the model

| Part | Size in the pack | Use for each token |
|---|---|---|
| Experts: 40 layers of 256 | 8.71 GB | 8 in each layer, 320 in total |
| Shared weights, 8-bit | 1.81 GB | Almost all |
| Output head, 8-bit | 0.52 GB | All |
| Input embedding, 8-bit | 0.52 GB | One row |
| Small tensors, bf16 | 0.06 GB | Almost all |
| Engram table, ternary | 4.42 GB | 16 rows |

The model has 30 Gated DeltaNet layers and 10 sparse attention layers.
It also has four residual streams, called hyper-connections.
The Engram table is a hashed table of token pairs and triples. The reference code calls it PLE.

### Reference

The reference is `modeling_qwen4_moe.py` in Hugging Face transformers at commit `cf82933`.
The weight format reference is `unpack.py` in the pack at revision `0fd0bfd`.

### Traps

Each item comes from the reference code or the pack files.

- `norm_topk_prob` is absent from `config.json`. Its default is true, so the 8 router weights add to 1.
- `config.json` overrides class defaults. Examples are `hc_lowrank` 256 and `indexer_head_dim` 128.
- `RMSNorm` multiplies by `1 + weight`. The gated norm in Gated DeltaNet multiplies by `weight`.
- `ple_layer_ids` starts at 1. The value 2 means layer index 1.
- The Engram code fills missing history with token 248044. Generation stops at 248046 or 248044.
- Read the Engram offsets, table sizes, and multipliers from `small.safetensors`. Do not calculate them.
- For an expert, apply the 512-point Hadamard transform to the input first. Then apply the sign vector.
- The Hadamard rule applies to the 2048-wide input and to the 512-wide input of `down_proj`.
- Sparse attention selects at most 2,048 tokens in complete blocks of 4, plus the incomplete block.
- The tokenizer uses `ignore_merges: true`.
- The chat template always starts with a system message about the reasoning effort.

## 4. Approaches

| Approach | Advantage | Disadvantage |
|---|---|---|
| A. New Rust engine | Smallest binary. Full control of memory and flash reads. | Most work. We must prove that the output agrees with the reference. |
| B. Port the [PTQ1_S patch](https://huggingface.co/mehmetmilly/Pack-of-Pups-Mac-GGUF) for llama.cpp to Android | Least work. A NEON kernel for Mac exists. | Needs a fork with two patches. We found no public Android result. |
| C. Add the model to [BigMoeOnEdge](https://github.com/Helldez/BigMoeOnEdge) | Has an expert cache and an Android build. | Uses the llama.cpp API. It needs a new ternary type there. |

The owner chose approach A for a small engine with better tuning.

The evidence for better speed has two sides:

- [RegLUT](https://arxiv.org/html/2612.08817) reads prompts 2.9 times faster than the llama.cpp ternary kernel on a Cortex-A78AE board.
- RegLUT does not make single-token generation faster. It uses the llama.cpp kernel for that step.

- RegLUT needs one scale for each row. Pack-of-Pups has a different multiplier for each group of 4 weights.

So we cannot use RegLUT directly, and we do not promise a speed gain over llama.cpp.
The gain that we expect comes from control of memory, flash reads, and snapshots.

## 5. Design

### 5.1 Parts

One crate makes one static binary for `aarch64-unknown-linux-musl`. The same code runs on the Mac for tests.

| Command | Function |
|---|---|
| `pocket-moe pack <pack-dir> <model-file>` | Converts the pack to the model file. Runs on the Mac. |
| `pocket-moe serve <model-file>` | Starts the API and the chat page. |
| `pocket-moe bench <model-file> <token-file>...` | Measures prompt speed, generation speed, cache hits, and flash reads. |
| `pocket-moe bench --kernels` | Measures the kernels without a model file. |
| `pocket-moe screen` | Shows the state of the server on the outer screen, without Android. |

| Module | Responsibility |
|---|---|
| `pack` | Reads the pack and writes the model file |
| `kernels` | Holds NEON kernels, each with a scalar version for tests |
| `store` | Reads experts and Engram rows from flash, and holds the expert cache |
| `model` | Calculates the layers and holds the state |
| `text` | Holds the tokenizer, chat template, and tool-call parser |
| `generate` | Makes replies, and holds the snapshots |
| `server` | Holds HTTP, the request queue, and the chat page |
| `screen` | Holds the font, the display driver, and the values on the outer screen |

### 5.2 Model file

The pack stores each expert in six tensors across two files. The pieces do not start at disk-block limits.
The `pack` command therefore writes one new file of about 16.2 GB.

- An expert is one continuous record of 860,160 bytes. This is exactly 210 disk blocks of 4 KiB.
- A record has 12,288 groups of 256 weights.
- A group has 52 bytes of base-3 digits, 16 bytes of step codes, and a 2-byte scale.
- An Engram row is 28 bytes: 26 bytes of digits and a 2-byte scale.
- A disk block holds 146 Engram rows and some padding. One block read thus gets a full row.
- The conversion loses no data. `pack` decodes each record and compares it with the source values.

The 2-bit layout needs 1,007,616 bytes for each expert. It needs 17% more flash time and cache space.
The dense layout needs more compute to decode each expert. It makes each missing expert faster and holds more experts in the cache.
The engine uses the dense layout. [ADR 1](../adr/0001-expert-layout.md) gives the measured times.
The model file also holds `tokenizer.json`, so the phone needs only one file.

### 5.3 Weights in memory

- Shared weights, the output head, and the small tensors always stay in memory.
- The input embedding and the Engram table stay on flash.
- The engine allocates the expert cache at start. Its size does not change.
- The engine reads flash with direct I/O, so the Linux page cache does not compete for memory.

### 5.4 Generation

1. The engine guesses 6 experts of a layer and starts to read them from flash. Then it calculates the attention.
2. The router of the layer selects 8 experts.
3. The store returns the experts that are in the cache. Reader threads get the others from flash.
4. The compute threads start with the cached experts while the reads continue.
5. A missing expert replaces the least recently used expert. [ADR 2](../adr/0002-expert-cache.md) gives the reasons.

The kernels use SDOT. Activations are 8-bit integers with a scale for each block, in [two steps](../adr/0004-two-step-activations.md).
The step multipliers are 16-bit fixed-point numbers with 11 fraction bits.

### 5.5 Prompts

The engine calculates a prompt in batches, one layer at a time.
It groups the tokens of a batch by expert, so it loads each necessary expert one time for each batch.
The kernel for batches decodes each expert one time and then uses SDOT for all its tokens.

The first version of this section used lookup tables, as RegLUT does.
We removed them, because each group of 4 weights has its own multiplier.

A batch of more than about 100 tokens uses almost all 256 experts of each layer.
So each batch reads almost all experts that are not in the cache:

- With Android active, this is about 7.3 GB, or 7 s for each batch.
- Without the Android interface, this is about 3.2 GB, or 3 s for each batch.

The batch size is therefore 512 tokens for long prompts.
Reader threads get the experts of the next layer while the compute threads calculate the current layer.

### 5.6 State and snapshots

Gated DeltaNet state cannot go back to an earlier token. A cache for prefixes thus needs snapshots.
A snapshot holds these items:

- The Gated DeltaNet matrices, which use 63 MB
- The convolution states
- The last two token IDs for the Engram hash
- The incomplete block of the sparse attention index
- The token count, which shows the valid part of the attention cache

The engine makes a snapshot at three points:

- After the system prompt
- After the last user or tool message, before the reply starts
- After the reply

The second point is necessary because many clients do not send the thinking text back.
In that case, the tokens after that point do not match the snapshot after the reply.

For a new request, it finds the longest snapshot that matches the tokens and continues from there.
It keeps the snapshots of up to 4 chats, as [ADR 5](../adr/0005-several-chats.md) explains.
It saves the system-prompt snapshot and its attention cache to flash, so a restart keeps them.
It does not save a system prompt below 256 tokens. [ADR 3](../adr/0003-snapshots.md) gives the reasons.

### 5.7 Memory budget

Values are in GB (10^9 bytes). The attention cache uses 21 KB for each token.

| Item | Android active | Without Android interface |
|---|---|---|
| Available memory | 5.4 | about 10 (from the old report, not measured) |
| Resident weights | 2.4 | 2.4 |
| Attention cache | 0.35 for 16,384 tokens | 0.69 for 32,768 tokens |
| Snapshots | 0.19 for 3 | 0.25 for 4 |
| Work buffers | 0.2 | 0.2 |
| Reserve for the system | 0.8 | 0.8 |
| **Expert cache** | **1.5 (17% of experts)** | **5.6 (64% of experts)** |

The table is for one chat. Each more chat needs about 0.2 GB, and 21 KB for each token.
Options set the context length, the number of chats, and the cache size. The defaults are 16,384 tokens, 4 chats, and 1.5 GB.

Without root, the process can lock only 64 MB of memory. Android can then move weights to compressed swap.
The `bench` command reports swap use and page faults, so we can see this effect.

### 5.8 API and chat page

| Path | Function |
|---|---|
| `POST /v1/chat/completions` | Messages, `stream`, `tools`, `temperature`, `top_p`, `top_k`, `max_tokens`, `stop` |
| `GET /v1/models` | Returns one model |
| `GET /status` | Returns the state of the server and the last speed, without text of a chat |
| `GET /` | Returns the chat page |

- `chat_template_kwargs.enable_thinking` and `reasoning_effort` control thinking, as in the model card.
- The reply puts thinking in `reasoning_content` and tool calls in `tool_calls`.
- Sampling defaults come from the model card: temperature 1.0, top-p 0.95, top-k 20.
- If the client disconnects, the engine stops the request.
- The server listens on `127.0.0.1` by default. Another address requires an API key.
- A `POST` request must have the content type `application/json`. A server without a key accepts only an IP address or `localhost` in the `Host` header. So a web page in a browser cannot use the API.
- The chat page is one HTML file in the binary. It has a message list, a thinking switch, and a stop button.
- The browser keeps the chat history. The page loads nothing from the internet.

## 6. Speed model

Time for one token = shared scan + expert compute + other work + missing experts × 0.83 ms.

| Part | Time | Source |
|---|---|---|
| Shared scan, 2.3 GB | 90 ms | Measured |
| Expert compute | 32 to 43 ms | Measured with the 2-bit layout |
| Other work | 20 ms | Assumption. It was too low. |
| Each missing expert | 0.83 ms | Calculated from 1.04 GB/s |

With no missing experts, the result is 142 to 153 ms, or about 6.5 to 7 tokens/s.
So the shared weights set the limit, and a larger cache cannot exceed it.
A cooler phone with higher clock speeds may change the result.

| Target | Android active | Without Android interface |
|---|---|---|
| Generation | 3 tokens/s | 5 tokens/s, which needs a hit rate of about 80% |
| New prompt text | 15 tokens/s | 25 tokens/s |

The prompt targets are estimates. Flash reads permit about 70 tokens/s for batches of 512 with Android active. We did not measure the compute part.
At 15 tokens/s, a new prompt of 4,000 tokens takes about 4.5 minutes. This is the reason for snapshots.
The generation targets depend on the hit rate, which section 9 measures first.
The engine does not reach the targets with Android active. [Measurements](../research/measurements.md) has the measured speed.

## 7. Dependencies

- The engine uses the Rust standard library for threads and files.
- It uses `serde_json` for JSON.
- It uses `tokenizers` without default features and with `fancy-regex`, so the build needs no C compiler. The first plan step checks this build.
- It uses `dlmalloc` for small blocks of memory, because the allocator of musl returns them to the kernel too often.
- It uses no async runtime. Each connection has one thread, with a maximum of 32. One thread controls the model.
- The chat template is Rust code, because the engine supports one model only.

## 8. Correctness

The Mac has 24 GB of memory and cannot hold the 111 GB reference model.
A Python tool in `tools/` therefore runs the reference one layer at a time, for fixed token lists.
It loads one layer with `unpack.py`, calculates all tokens, saves the result, and then loads the next layer.
This gives true reference output for each layer and for the final logits.

| Check | Pass condition |
|---|---|
| Model file | Decoded values equal the `unpack.py` formula in float32, before the Hadamard step |
| Kernels | NEON integer sums equal the scalar version exactly |
| Each layer | Relative error is at most 2% for each layer with reference input |
| Final logits | Mean KL divergence is at most 0.01 over 2,000 tokens or more |
| Final logits | The most likely token is the same for at least 97% of the tokens |
| Long context, more than 4,096 tokens | Mean KL divergence is at most 0.02 |
| Long context, more than 4,096 tokens | The most likely token is the same for at least 95% of the tokens |
| Snapshots | A restored snapshot gives the same logits as the original state |
| Text | Token IDs equal `apply_chat_template` for chats with tools, thinking, and Vietnamese text |

8-bit activations prevent exact output. The limits for layers and logits are our proposal.

The first limit for long context was 0.01 and 97%. The engine did not pass it, so we measured the noise of the reference.
The table shows the difference from the float32 reference. The engine is nearer to it than the reference with bf16 arithmetic.
The new limits are close to the result of one long chat. They find later errors, but they are not an independent proof.

| Chat | Engine | Reference with bf16 |
|---|---|---|
| `vi_chat` | 0.011, 95.5% | 0.022, 94.2% |
| `en_notes` | 0.014, 96.5% | 0.024, 95.1% |
| `vi_tool` | 0.014, 96.1% | 0.025, 94.5% |
| `long_doc`, 5,827 tokens | 0.019, 95.1% | 0.037, 94.7% |

The model itself is weak in Vietnamese. It can repeat words without end, mix Chinese words into the text, or write broken characters.
We gave such a text to the reference. It selected the same token for 99.1% of the text, so the engine is not the cause.

## 9. Order of work and early stops

We test the largest risks before we write the full engine.

1. **Reference tool and cache test.** Record the selected experts for prompts that look like bot messages. Simulate cache rules at 1.5 GB and 5.6 GB. If the hit rate at 5.6 GB is below 65%, stop and review the targets. At 65%, the speed model gives about 4 tokens/s.
2. **Kernel test.** Measure the dense expert layout on the phone. If it makes a token slower than the 2-bit layout, use the 2-bit layout.
3. **Model file.** Write `pack` and its checks.
4. **Model on the Mac.** Pass the layer and logit checks.
5. **Model on the phone.** Add flash reads and the expert cache. Measure with Android active.
6. **Server, tools, chat page, and snapshots.**
7. **Phone without the Android interface.** Do section 10. Then measure again and run for 24 hours.

Steps 1 to 6 do not need root.

### Results

Steps 1 to 6 are complete, and the engine works without the Android interface. The run of 24 hours in step 7 is open.
The engine did not meet its speed targets. [Measurements](../research/measurements.md) has the results.

## 10. Phone and bot

- [Root guide](../guides/root-z-fold-3.md): the steps from a Mac
- [ADR 6](../adr/0006-phone-without-interface.md): operation without the Android interface
- [Bot design](2026-12-22-bot-design.md): the bot on the same phone

These rules keep the engine separate from the bot:

- The bot is a separate process. It uses the API at `127.0.0.1:8765`, like any other client.
- The engine contains no bot code, no connector code, and no account data.

## 11. Out of scope for version 1

- GPU and NPU code
- 4-bit shared weights. They can save about 45 ms for each token, but they change the model output. The owner decided against them on 2026-12-22.
- A draft model for speculative decoding. We found none for this model. The engine reads a batch only about 2 times faster than single tokens, so the maximum gain is small.
