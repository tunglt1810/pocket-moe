# Use the API

Set the base URL of your OpenAI client to `http://127.0.0.1:8765/v1`. Most clients then work, because the server uses the chat completions format.

| Path | Result |
|---|---|
| `POST /v1/chat/completions` | A reply, streamed or complete |
| `GET /v1/models` | The one model |
| `GET /status` | What the server is doing, without any chat text |
| `GET /` | The chat page |

## Request fields

`messages`, `stream`, `tools`, `temperature`, `top_p`, `top_k`, `max_tokens`, and `stop` work as usual. The defaults come from the model card: temperature 1.0, `top_p` 0.95, `top_k` 20.

- **Turn thinking off** with `"chat_template_kwargs": {"enable_thinking": false}`. At this speed you usually want that. If you leave it on, the thoughts come in `reasoning_content`.
- **Send `"keep_chat": false`** with a single request, such as a summary. Otherwise it can push another chat out of memory.
- **Keep the system prompt the same.** The server saves its state after the system prompt and reads only what follows. If the prompt contains the time, the server reads everything again for each request. Put the time in the user message.

If the client disconnects, the server stops the reply.

## Options of `serve`

| Option | Default | Use |
|---|---|---|
| `--cache-mb` | 1500 | Memory for experts. More is faster. Lower it if Android stops the server. |
| `--chats` | 4 | Chats that stay in memory. A short one uses about 0.2 GB, a full one about 0.65 GB. |
| `--context` | 16384 | Longest chat, in tokens |
| `--host` | 127.0.0.1 | Any other address needs `--api-key` |
| `--port` | 8765 | |
| `--api-key` | none | Clients send it as a bearer token |

The [always-on phone](always-on.md) uses 5000 and 2.

When memory already holds that many chats, a new one replaces the chat that you have not used for the longest time. If you return to that chat, the server reads its history again, which can take minutes.

Without a key, the server only answers if the address in the URL is an IP address or `localhost`. This stops web pages in your browser from using it.

## Files

The server writes `model.state` next to the model file. It holds the last system prompt of 256 tokens or more, so a restart is fast. The file contains the text of that prompt as token IDs.

## Status

```json
{"state": "writing", "seconds_without_progress": 0, "waiting": 1, "replies": 12, "errors": 0, "total_tokens": 1743,
 "reply": {"tokens": 34, "tokens_per_second": 4.1}, "last_reply": {"seconds_ago": 60, "tokens": 80, "tokens_per_second": 3.9}}
```

`state` is `idle`, `reading` (the prompt), or `writing`. `waiting` counts the requests in the queue.
