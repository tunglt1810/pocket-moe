# ADR 2: The expert cache uses LRU and guesses the next experts

Date: 2026-12-21. Status: accepted.

## Context

The cache holds 17% of the experts at 1.5 GB. Each missing expert costs about 2 ms, because a layer waits for its own reads.

## Decision

- The cache replaces the least recently used expert.
- For one token, the engine guesses 6 experts of a layer before it calculates the attention of that layer. It uses the mixer and the router of the expert block with the streams from before the attention.
- Flash reads the guessed experts at the same time as the attention calculation.
- For a batch of more than 100 tokens, the engine reads all experts of the next layer.

## Reasons

- In a simulation with 8 recorded chats, LRU had a median hit rate of 79.6% at 1.5 GB. A rule with use counts (LFU) had 68.6%.
- On the Mac, 6 guesses found 40 of 74 missing experts for each token and read 19 wrong experts.
- On the phone, the guesses decreased the flash wait from 157 ms to 64 ms for each token. The speed increased from about 1.9 to 2.2 tokens/s.
- We also tried 4 and 8 guesses. They were not faster.
- The input of the attention is a bad source for guesses. With it, 6 guesses found 27 missing experts and read 69 wrong experts.
- A division of each read into 2 or 4 parts did not make the reads faster.

## Consequences

- Wrong guesses add about 20% to the flash reads.
- `hits` in `bench` includes experts that are on the way from flash. The value "MB read for each token" shows the real reads.
