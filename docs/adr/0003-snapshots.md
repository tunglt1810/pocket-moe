# ADR 3: Snapshots at fixed points of the prompt

Date: 2026-12-21. Status: accepted. [ADR 5](0005-several-chats.md) extends it to several chats.

## Context

The state of Gated DeltaNet cannot go back to an earlier token.
A bot sends the same system prompt and the same history again with each request.

## Decision

The engine keeps 3 snapshots: after the system prompt, after the last message, and after the reply.
Each request starts from the longest snapshot that agrees with its tokens.
The engine writes the state after a system prompt of 256 tokens or more to a file next to the model file.

## Reasons

- The point after the last message is necessary, because many clients do not send the thinking text back.
- A short system prompt takes only some seconds to read again. Its file has about 66 MB.
- The engine adds the expert outputs in a fixed order. A restored snapshot thus gives exactly the same logits as the original state, and a test checks this.

## Consequences

- The fixed order needs 33 MB of work memory for a batch of 512 tokens.
- The state file contains the text of the system prompt as token IDs.
