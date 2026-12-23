# ADR 1: Experts use a dense base-3 layout

Date: 2026-12-20. Status: replaced by [ADR 7](0007-codebook-weights.md).

## Context

Each token uses 320 experts, and most of the memory is for cached experts.
A record can hold each weight in 2 bits, or hold 5 weights in one byte with base-3 digits.

## Decision

An expert is one record of 860,160 bytes with base-3 digits.
The 2-bit layout needs 1,007,616 bytes.

## Reasons

We measured both layouts on the phone. The table shows the time of flash reads plus expert rows for each token.

| Cache | Base-3 | 2-bit |
|---|---|---|
| 1.5 GB | 98 ms | 108 ms |
| 5.6 GB | 48 ms | 40 ms |

The phone runs with the smaller cache until the Android interface is off.

## Consequences

- With a cache of 5.6 GB, the 2-bit layout is about 8 ms faster for each token.
- On 2026-12-22, the phone ran without the Android interface and with a cache of 4.5 GB. A token took about 250 ms, and its experts took 95 ms with flash reads. The table gives a gain of 17% of the expert time at most, which is about 6% of a token. The limit for a change was 10%, so the layout stays. This is a calculation, not a test of the 2-bit layout in the engine.
- A change of the layout needs a new model file and new kernels.
