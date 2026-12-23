# ADR 7: Codebook experts, 4-bit shared weights, and guessed tokens

Date: 2026-12-23. Status: accepted. This ADR replaces [ADR 1](0001-expert-layout.md) and [ADR 4](0004-two-step-activations.md).

## Context

With Pack-of-Pups, a reply had 3.2 to 3.4 tokens/s. One guessed token for each pass did not help, because each more token in a pass was too expensive.
off-grid-ai publishes [other weights](https://huggingface.co/off-grid-ai/qwen4-35b-a3b-phone) of the same model. In a trial, one more token in a pass used much less time with these formats.

## Decision

- The engine reads the weights of [off-grid-ai/qwen4-35b-a3b-phone](https://huggingface.co/off-grid-ai/qwen4-35b-a3b-phone) and does not read Pack-of-Pups.
- An expert has 2-bit codes and small tables of levels (codebooks). A record is 843,776 bytes.
- Most shared weights and the Engram table have 4 bits.
- Activations use one 8-bit step.
- The MTP layer guesses up to 7 tokens for each pass. It stops after a guess with a probability below 0.8, and it does not use a guess below 0.7.
- The engine uses 8 experts for each token, as the original model does.

We wrote the code from the file format. The code that off-grid-ai publishes for these weights has no license, so we did not copy it.

## Reasons

All values are from the phone without the Android interface.

| | Pack-of-Pups | New weights |
|---|---|---|
| Speed of 5 replies | 3.2 to 3.4 tokens/s | 6.2 to 9.2 tokens/s |
| Prompt of 5,538 tokens | not measured | 16.8 tokens/s |
| Correct tool and arguments, 52 bot messages | 52, on the Mac | 49, then 52 with better instructions for the bot |

- The new weights had a cache of 6 GB in the speed test, and Pack-of-Pups had 4.5 GB.
- With 4 experts for each token and no guesses, a reply had about 7.2 tokens/s. We kept 8 experts, because the publisher measured a better agreement with the original model: 90.5% against 87.4%.
- With uncertain guesses, a Vietnamese reply was slower than without guesses: 4.1 against 5.2 tokens/s. Each wrong guess reads experts from flash.

## Consequences

- The guesses do not change a reply. A test compares the tokens with and without guesses.
- The new weights select the same next token as Pack-of-Pups for 75% of the tokens. Both are approximations of the same model, so this value does not show which one is better.
- The reference output in `tools/` is for Pack-of-Pups. The slow tests that use it do not pass with the new weights.
- A chat with 16,384 tokens uses about 645 MB with its snapshots. The always-on phone therefore keeps 2 chats and has a cache of 5 GB.
