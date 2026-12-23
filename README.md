# pocket-moe

pocket-moe turns a phone that you no longer use into a private AI assistant. Today it supports one phone, the Galaxy Z Fold 3, which runs Qwen4-35B-A3B by itself at 5 to 9 tokens per second.

You get:

- an API that works with OpenAI clients
- a chat page
- a personal bot with reminders, check-ins, and notes, in the browser or in Telegram

I started it because the inner screen of my phone broke and a repair costs too much. It is a personal project, and I have only run it on that one phone, an `SM-F926B`. The goal is that you can choose a model that fits your own phone. The [vision and roadmap](docs/vision.md) show how to get there.

## How it works

The model file is 22.8 GB, and the phone has 12 GB of memory. That works because the model is a mixture of experts (MoE): it has 10,240 small parts, and each token needs only 320 of them. The shared parts stay in memory. The experts come from flash when a token needs them, and the ones used most stay in a cache.

The engine is written in Rust and runs only this model for now. It doesn't use llama.cpp, and the phone needs no Python or Linux chroot.

## Speed

These numbers are from a rooted phone with the Android interface off:

| | Tokens per second |
|---|---|
| Writing a reply | 5 to 9, fastest for code |
| Reading a new prompt | 15 to 20 |

The first reply after a start is slower, because the cache is empty. I haven't measured the current weights with Android running, but expect much less. See [all measurements](docs/research/measurements.md).

## Before you use it

- **Long prompts take time.** The phone needs about 5 minutes to read 5,500 new tokens. It saves the system prompt, so it reads that only once.
- **Set `max_tokens`.** The model can repeat itself without end.
- **Check facts.** The weights are compressed to 2 to 4 bits, which costs some quality. I tested tool calls well, and long conversations only a little.
- **Only one reply at a time.** Other requests wait.
- **Telegram is untested.** The bot passes its tests with a simulated Telegram, but I haven't connected it to the real one yet. Its web page works on the phone.

## Quick start

You can try it without root. You need:

- an Apple silicon Mac with Rust, `adb`, `hf`, and about 50 GB of free disk space
- a Galaxy Z Fold 3 with USB debugging on and 25 GB of free storage

1. Download the weights from [off-grid-ai/qwen4-35b-a3b-phone](https://huggingface.co/off-grid-ai/qwen4-35b-a3b-phone) and the tokenizer from [LoyalAI/Pack-of-Pups](https://huggingface.co/LoyalAI/Pack-of-Pups). The commands get the versions that I tested.

   ```sh
   hf download off-grid-ai/qwen4-35b-a3b-phone --revision 6bf182da8b0b9516ac30a249721630d3e9245f40 --local-dir .tmp/pack \
     router-e256.gguf d4-hc.gguf d-qkv-iq4.gguf nord-mtp-h4s300.gguf trunk-slim.gguf \
     nord-draft-vocab.bin qwen4-experts-nvq2-v3hi.nvq
   hf download LoyalAI/Pack-of-Pups tokenizer.json --revision 0fd0bfd5114e9bb85a1423a2908c6eac22ccdc66 --local-dir .tmp/pack
   ```

2. Convert them to one file and copy it to the phone.

   ```sh
   cargo run --release -- pack .tmp/pack .tmp/model.pmoe
   tools/phone.sh push .tmp/model.pmoe
   ```

3. Build for the phone and start the server.

   ```sh
   rustup target add aarch64-unknown-linux-musl
   tools/phone.sh run serve model.pmoe
   ```

4. In a second terminal, forward the port.

   ```sh
   adb forward tcp:8765 tcp:8765
   ```

Open <http://127.0.0.1:8765> to chat, or call the API:

```sh
curl http://127.0.0.1:8765/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "Hello"}], "temperature": 0.3, "max_tokens": 200}'
```

To remove everything from the phone, run `tools/phone.sh clean`. This deletes the model, the bot with its key, notes, and jobs, and the Tailscale login.

## Go further

- [Use the API](docs/guides/api.md): request fields, server options, and status
- [Root the phone from a Mac](docs/guides/root-z-fold-3.md): this erases the phone
- [Run it as an always-on server](docs/guides/always-on.md): no Android interface, a status page on the outer screen, access through Tailscale, and a 60% charge limit
- [Use the bot](docs/guides/bot.md): its web page, Telegram, and commands

For the design and the reasons behind it, see [docs](docs/README.md).

## Development

```sh
cargo test --release --workspace
```

This runs without the model. The tests marked `ignored` need the model file. Some of them compare the engine with a reference for the earlier weights, and they [don't pass with the current ones](docs/adr/0007-codebook-weights.md).

| Folder | Content |
|---|---|
| `src` | The engine, the server, and the outer screen |
| `bot` | The bot, a separate program that only uses the API |
| `deploy` | The boot script for a rooted phone |
| `tools` | `phone.sh` for the phone, and Python tools for the reference output |

## License and credits

The code has the [MIT license](LICENSE). The model is not in this repository. These parts come from others, all under Apache 2.0:

- **Weights:** [off-grid-ai/qwen4-35b-a3b-phone](https://huggingface.co/off-grid-ai/qwen4-35b-a3b-phone), a compressed version of Qwen4-35B-A3B by Qwen.
- **Tokenizer:** [LoyalAI/Pack-of-Pups](https://huggingface.co/LoyalAI/Pack-of-Pups). This project also ran its weights at first.
