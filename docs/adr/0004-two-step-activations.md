# ADR 4: Activations use two 8-bit steps

Date: 2026-12-21. Status: replaced by [ADR 7](0007-codebook-weights.md).

## Context

The kernels use 8-bit activations. The model is sensitive: a small error makes the router select another expert, and then the error grows.

## Decision

The engine quantizes each activation, then quantizes the error of the first result.
It multiplies the weights with both parts and adds the results. All matrices with integer weights use this method.

## Reasons

The table compares the output with the float32 reference for 7 chats.

| Activations | Mean KL divergence | Same most likely token |
|---|---|---|
| One step | 0.0151 | 95.9% |
| Two steps for shared weights only | 0.0111 | 96.7% |
| Two steps for all weights | 0.0089 | 97.1% |

On the phone, the shared weights take the same time with one or two steps, because memory sets the limit.
The experts need about 10 ms more for each token.

## Consequences

- A prompt batch needs more compute, because its tokens share each read of the weights.
