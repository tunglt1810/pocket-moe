# ADR 5: Several chats in memory

Date: 2026-12-22. Status: accepted.

## Context

[ADR 3](0003-snapshots.md) kept the state of one chat.
The owner wants to use the bot and the chat page at the same time.
Each message on the chat page removed the state of the bot. The bot then read its prompt again, which takes minutes.

## Decision

The engine keeps the state of up to 4 chats in memory. The option `--chats` changes this number.
Each chat has its own attention cache and its own 3 snapshots.
If all places are in use, a new chat replaces the chat that had no request for the longest time.
A new chat copies the system prompt from another chat if both have the same one.
A request with `"keep_chat": false` gives its place to the next new chat. So many single requests of a bot use one place.
The engine still makes one reply at a time.

## Reasons

- A copy on flash uses less memory, but each change of the chat writes 0.1 to 0.3 GB. That wears out the flash, and it leaves the text of the chat on the phone.
- Two replies at the same time divide the speed of the processor between them.

## Consequences

- A short chat uses 0.22 GB on the phone. Each more token uses 21 KB.
- The phone had 2.0 GB of free memory with 4 short chats and an expert cache of 4.5 GB. Four chats with 16,384 tokens each need 1.4 GB more. In that case, decrease `--chats` or `--cache-mb`.
- A client that removes old messages from its history looks like a new chat. It uses only the system prompt again, and it can replace another chat.
