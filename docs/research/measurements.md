# Measurements

All values come from one Galaxy Z Fold 3 (`SM-F926B`). In the tables, a speed without a unit is in tokens/s.

## Flash and processor, 2026-12-20

A throwaway program measured these medians. Its ternary kernel matched a scalar version on 2,000 rows.

| Test | Result |
|---|---|
| Random expert reads, 848 KiB, direct I/O, 2 to 16 readers | 1.04 GB/s |
| Random 4 KiB reads, 16 readers | 41,000 reads/s |
| Scan of 8-bit weights, 4 large cores | 25.5 GB/s |
| Scan of 4-bit weights, 4 large cores | 25.8 GB/s |
| Compute for 320 experts, 4 large cores | 32 ms, then 43 ms after 60 s |

These conditions limit the values:

- Android was active and the phone was not rooted.
- The system held the large cores at or below 1.56 GHz when we read the limit. Their maximum is 2.42 GHz and 2.84 GHz.
- `sched_setaffinity` failed for some threads, so some multi-core tests were partly unpinned.
- The kernel used a 2-bit expert layout. The engine uses a denser layout. [ADR 1](../adr/0001-expert-layout.md) gives its times.

## Engine with Android active, 2026-12-21

The phone had no root.

**Cache.** The median hit rate with the LRU rule was 79.6% at 1.5 GB, 93.8% at 3 GB, and 98.4% at 5.6 GB.

**Speed with Android active and a cache of 1.5 GB.** The targets were not met.

| Test | Result | Target |
|---|---|---|
| Generation, cool phone | 2.2 to 2.5 tokens/s | 3 |
| Generation, 10 to 30 minutes of continuous requests | 1.9 tokens/s | 3 |
| New prompt of 1,673 tokens | 7.0 tokens/s | 15 |
| New prompt text of about 100 tokens | 4 to 5 tokens/s | 15 |

Two changes made the engine faster, but not fast enough:

- Groups of 8 tokens for each read of the weights increased the speed of a 578-token prompt from 3.5 to 7.0 tokens/s.
- Guessed experts increased the generation speed from 1.9 to 2.2 tokens/s.

Before the guesses, a token took about 495 ms. Flash waits used 155 ms, experts 121 ms, and shared weights 173 ms.
The [speed model](../specs/2026-12-20-engine-design.md#6-speed-model) expected 90 ms for the shared weights and 32 to 43 ms for the experts.

**Snapshots.** The system prompt had about 1,660 tokens.

| Request | First token |
|---|---|
| First request | 239 s |
| Second request with the same system prompt | 3.6 s |
| Request after a restart of the server | 4.4 s |

**Continuous use.** The server answered 51 requests in 30 minutes. The same process was active at the end.

| Value | Start | End |
|---|---|---|
| Process memory | 4.27 GB | 4.37 GB |
| Process swap | 0 | 0 |
| Battery temperature | 32.8 °C | 38.1 °C |
| Skin temperature | 41.4 °C | 44.5 °C |
| Clock limit of the fast cores | 1.42 GHz | 1.08 GHz |

## Engine without the Android interface, 2026-12-22

The phone had root. Each value is from one short run with the 130-token prompt `vi_chat`.

| | Reply | Prompt | Hits | Clock limit of the fastest core at the end |
|---|---|---|---|---|
| Android active, 2.5 GB cache | 3.03 | 8.5 | 94.1% | 1.56 GHz |
| Without the interface, 4.5 GB cache | 3.36 | 8.7 | 95.7% | 2.84 GHz |

**Correction of the same day.** A profile showed that the compute threads waited 20% of the time. After the correction, a reply of 140 tokens from a cold cache went from 3.57 to 4.18 tokens/s. A different question gave 3.93 tokens/s.
The table shows the mean time of a token in the last part of the first reply.

| Part | Before | After |
|---|---|---|
| Experts, with 10 ms of flash reads | 103 ms | 95 ms |
| Attention and Gated DeltaNet | 72 ms | 59 ms |
| Stream mixers | 43 ms | 30 ms |
| Output head | 22 ms | 19 ms |
| Other | 29 ms | 22 ms |

The kernels now use 80% of the processor time.

**Larger expert cache.** Each value is the mean of two runs, in the order 4.5, 5.6, 5.6, and 4.5 GB. All runs used one chat.

| | 4.5 GB | 5.6 GB |
|---|---|---|
| Reply, `vi_chat` | 3.81 | 3.86 |
| Reply, `en_code` | 3.66 | 3.93 |
| Prompt, `vi_chat` | 9.2 | 8.7 |
| Prompt, `en_code` | 8.8 | 8.7 |
| Hits, `vi_chat` and `en_code` | 95.7%, 96.2% | 96.7%, 97.6% |
| Free memory during a run | 2.9 GB | 1.5 to 1.6 GB |
| Swap of the process at the start | 0 | 101 to 133 MB |

The larger cache makes replies about 4% faster, but the phone then uses swap with only one chat. Three more chats need about 0.7 GB more. So the boot script keeps 4.5 GB.
No setting met the targets of 5 tokens/s for a reply and 25 tokens/s for a prompt.

**Changes without use:**

- Higher minimum clocks for the memory and the processor gave no gain.
- A higher limit for the memory clock (`cpu-llcc-ddr-bw`, from 6515 to 12191) gave no gain. The processor cores read at most 28 GB/s at each setting. One Cortex-A78 already reads 24 GB/s.
- The kernel of the phone gives no huge pages.
- Without the expert guesses, a reply from a cold cache was slower: 3.86 and not 4.05 tokens/s.

**Trials that we did not keep.** Each speed is the mean of two prompts and two runs, in a symmetric order.

| Version | Reply | Same best token, 7 chats | Same best token, `long_doc` |
|---|---|---|---|
| Current engine | 3.49 | 97.1% | 95.1% |
| One parallel step for the 8 experts of a token | 3.50 | Not measured | Not measured |
| The same, with 8-bit step multipliers | 3.65 | 96.88% | 94.92% |
| Limit | | 97% | 95% |

The 8-bit multipliers made the expert kernel faster, from about 62 to 48 ms for each token. But both chat tests were below their limits, so the engine keeps the 16-bit multipliers.

**Heat.** The current engine ran first and last in this test. The battery temperature increased from 34 °C to 40 °C in about 6 minutes, and the replies became 10% to 13% slower.

**Memory with a 4.5 GB cache.** The server used 7.2 GB at the start and 7.9 GB with 4 short chats. The phone then had 2.0 GB of free memory.

## Token guesses with the MTP layer of Qwen4, 2026-12-22

Pack-of-Pups has no MTP layer. We used the layer from `Qwen/Qwen4-35B-A3B-FP8` at revision `96ea0a8` without training.
The engine made 7 replies on the Mac at temperature 0.3. Then the layer guessed the next tokens from the final streams of the engine.
The table shows how often the guesses equal the tokens of the reply, for 45 random places in each reply.

| Reply | First guess | First two | First three |
|---|---|---|---|
| Email summary | 91% | 71% | 44% |
| Weekly report | 89% | 76% | 69% |
| Python code | 96% | 82% | 62% |
| Advice | 78% | 42% | 20% |
| Explanation | 80% | 51% | 40% |
| Answer from a text | 98% | 96% | 93% |
| Vietnamese | 33% | 16% | 7% |
| Mean | 81% | 62% | 48% |

The phone then read real replies in passes of 1 to 4 tokens. Android was active, and the expert cache had 2.5 GB.

| Tokens in a pass | Median time | Expert misses |
|---|---|---|
| 1 | 326 ms | 19 |
| 2 | 474 ms | 80 |
| 3 | 692 ms | 118 |
| 4 | 865 ms | 160 |

Only the pass with 1 token guesses its experts before it needs them, so its misses are not comparable.
With one guess, a pass gives 1.81 tokens. The times do not include the MTP layer or the return to an earlier state.

The same test without the Android interface gave these mean times. The clock limit was 2.15 GHz.

| Tokens in a pass | 3.6 GB cache | 3.6 GB cache, with expert guesses in each pass | 4.5 GB cache |
|---|---|---|---|
| 1 | 283 ms | 292 ms | 286 ms |
| 2 | 405 ms | 412 ms | 410 ms |
| 3 | 556 ms | 595 ms | 586 ms |
| 4 | 691 ms | 740 ms | 713 ms |

The runs had this order, and the phone became warmer, from 33 °C to 38 °C. So the table does not show that a smaller cache is faster.
We estimated 35 ms for the other work of a guess, so we expected replies that are about 16% faster.

### Result in the engine

We wrote one guess for each pass in Rust. Replies with and without guesses were equal, but not faster on the phone.
So the engine does not have this code now. The table shows the speed of 5 replies in tokens/s, at temperature 0, in the order of the runs.

| Run | Email | Report | Advice | Text | Vietnamese | Mean time for each token |
|---|---|---|---|---|---|---|
| Without guesses, 4.5 GB cache | 3.79 | 4.08 | 4.08 | 3.70 | 3.93 | 256 ms |
| With guesses, 3.6 GB cache | 3.55 | 3.92 | 3.52 | 3.91 | 3.44 | 273 ms |
| With guesses, 3.6 GB cache | 3.50 | 3.88 | 3.34 | 3.76 | 3.34 | 282 ms |
| Without guesses, 4.5 GB cache | 3.38 | 3.61 | 3.65 | 3.37 | 3.54 | 285 ms |

The phone became warmer in each run, from 29 °C to 40 °C. The mean of the two outer runs is 271 ms, and of the two inner runs 278 ms.
A later run with the same settings as the inner runs gave these mean times. In this run, 80% of the guesses were correct.

| Part of a pass with a guess | Mean time |
|---|---|
| MTP layer | 8 ms |
| Output head for the guess | 23 ms |
| Main model, 2 tokens, 59 expert misses | 467 ms |
| MTP attention cache | 3 ms |
| Return to the earlier state, only after a wrong guess | 7 ms |

The estimate was wrong because of the main model: a pass took 467 ms, not 405 ms.
A pass without a guess took 285 ms with 6 misses in the same run.
A cheaper output head and fewer misses can perhaps save 30 ms for each pass. We estimate that replies are then about 4% faster.
This is below our limit of 10%.

## Bot, 2026-12-22

| Test | Result |
|---|---|
| Correct tool and arguments, 52 messages, on the Mac | 52 |
| Memory of the bot on the phone | 3.1 MB |

## New weights, 2026-12-23

These are the weights of [ADR 7](../adr/0007-codebook-weights.md). Android was off. The two prompts were `en_code` and `vi_chat`, with 64 tokens for each reply.

| Experts for each token | Guesses | Cache | `en_code` | `vi_chat` |
|---|---|---|---|---|
| 8 | none | 5 GB | 5.07 | 5.18 |
| 8 | all | 5 GB | 7.26 | 4.12 |
| 4 | none | 5 GB | 7.38 | 7.08 |
| 4 | all | 5 GB | 6.55 | 4.76 |
| 8 | above 0.7 | 5.5 GB | 7.15 | 5.48 |
| 8 | above 0.7 | 6 GB | 7.90 | 5.91 |

Each value is from one run. The same settings without guesses gave 4.8 to 5.8 tokens/s in different runs, so small differences have no meaning.

A pass with 1 token and a cache of 5 GB took 176 ms. The wait for flash was about 40 ms of this time, and the experts were 31 ms.

**Memory.** With a cache of 5 GB and 2 chats of about 1,600 tokens, the process used at most 8.3 GB. The phone then had 1.3 GB of free memory.
Two full chats need about 0.7 GB more. This is a calculation, not a test.

**Bot.** The first test had 3 errors in 52 messages. After a change of the instructions, all 52 messages were correct, and also 18 new messages.
