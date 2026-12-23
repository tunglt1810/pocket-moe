"""Make reference output for Pack-of-Pups with the Hugging Face model, one layer at a time.

    python tools/reference.py .tmp/pack tools/prompts .tmp/reference

The full model needs 111 GB. This tool holds the weights of one layer only.
"""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from torch import nn
from transformers import AutoTokenizer
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextDecoderLayer, Qwen4MoeTextModel

NGRAM = "ple.ple_embedding.ngram_embedding"


class Rows(nn.Module):
    """An embedding that gets its rows from a function, so the table stays on disk."""

    def __init__(self, rows):
        super().__init__()
        self.rows = rows
        self.weight = torch.empty(0)

    def forward(self, ids):
        return self.rows(ids)


def fill(module, get, prefix):
    state = {name: get(prefix + name) for name in module.state_dict() if NGRAM not in name}
    state = {k: v.float() if v.is_floating_point() else v for k, v in state.items()}
    module.load_state_dict(state, strict=False, assign=True)
    left = [n for n, t in [*module.named_parameters(), *module.named_buffers()] if t.is_meta]
    if left:
        raise RuntimeError(f"no weights for {left}")
    return module.eval()


class LazyLayer(nn.Module):
    def __init__(self, config, index, get, prefix, ngram_rows, out, parts):
        super().__init__()
        self.args = (config, index, get, prefix, ngram_rows, out, parts)

    def forward(self, hidden, **kwargs):
        config, index, get, prefix, ngram_rows, out, parts = self.args
        with torch.device("meta"):
            layer = Qwen4MoeTextDecoderLayer(config, index)
        if layer.ple is not None:
            layer.ple.ple_embedding.ngram_embedding = Rows(ngram_rows)
        fill(layer, get, f"{prefix}layers.{index}.")
        layer.mlp.gate.register_forward_hook(lambda m, i, o: out["routes"].append(o[2].to(torch.uint8)))
        if index in parts:
            for name in ("ple", "attn_hyper_connection", "linear_attn", "self_attn", "mlp_hyper_connection", "mlp"):
                part = getattr(layer, name, None)
                if part is not None:
                    part.register_forward_hook(save_part(out, f"part.{index}.{name}"), with_kwargs=True)
            if hasattr(layer, "self_attn"):
                layer.self_attn.indexer.register_forward_hook(
                    lambda m, i, o: out.__setitem__(f"part.{index}.selected", o[0].to(torch.int32))
                )
        result = layer(hidden, **kwargs)
        if "hidden.0" in out:
            out[f"hidden.{index + 1}"] = result[0].clone()
        print(f"layer {index}", end=" ", flush=True)
        return result


def save_part(out, name):
    def hook(module, args, kwargs, result):
        source = args[0] if args else kwargs["hidden_states"]
        out[name + ".in"] = source[0].clone()
        results = result if isinstance(result, tuple) else (result,)
        out[name + ".out"] = results[0][0].clone()
        if name.endswith("hyper_connection"):
            out[name + ".weights"] = results[2][0].clone()

    return hook


@torch.no_grad()
def run_layers(config, get, prefix, tokens, last, hidden=False, parts=(), ngram_rows=None):
    config._attn_implementation = "eager"
    out = {"routes": []}
    if ngram_rows is None:
        def ngram_rows(ids):
            return get(f"{prefix}layers.{config.ple_layer_ids[0] - 1}.{NGRAM}.weight")[ids].float()

    with torch.device("meta"):
        model = Qwen4MoeTextModel(config)
    model.rotary_emb = type(model.rotary_emb)(config)
    model.embed_tokens = Rows(lambda ids: get(prefix + "embed_tokens.weight")[ids].float())
    fill(model.hyper_connection_mixer, get, prefix + "hyper_connection_mixer.")
    model.layers = nn.ModuleList(
        LazyLayer(config, i, get, prefix, ngram_rows, out, parts) for i in range(config.num_hidden_layers)
    )
    if hidden:
        out["hidden.0"] = model.embed_tokens(tokens).repeat(1, config.hc_count)
    final = model(input_ids=tokens[None], use_cache=False).last_hidden_state[0]
    out["logits"] = final[-last:].float() @ get("lm_head.weight").float().T
    out["routes"] = torch.stack(out["routes"])
    return out


def ngram_reader(pack):
    """Read single rows of the Engram table. The shards are parts of one long table."""
    rows, width = pack.meta["lookup_shape"]
    names = sorted(pack.meta["lookup"], key=lambda k: pack.meta["lookup"][k])
    files = [np.memmap(pack.folder / pack.meta["lookup"][n], dtype=np.uint8, mode="r") for n in names]
    codes = (rows * width + 4) // 5

    def one(row):
        raw, row = files[row // rows], row % rows
        digits = np.arange(row * width, (row + 1) * width)
        trits = raw[digits // 5] // 3 ** (digits % 5) % 3 - 1.0
        scale = np.frombuffer(raw[codes + 2 * row : codes + 2 * row + 2].tobytes(), "<f2")[0]
        return torch.tensor(trits * max(float(scale), 1e-8), dtype=torch.float32)

    def get(ids):
        flat = [one(i) for i in ids.flatten().tolist()]
        return torch.stack(flat).bfloat16().float().view(*ids.shape, width)

    return get


def load_pack(folder):
    spec = importlib.util.spec_from_file_location("unpack", folder / "unpack.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Pack(folder)


def encode_chat(tokenizer, chat):
    options = dict(tools=chat.get("tools"), tokenize=True, return_dict=False, **chat.get("options", {}))
    whole = tokenizer.apply_chat_template(chat["messages"], **options)
    start = tokenizer.apply_chat_template(chat["messages"][:-1], add_generation_prompt=True, **options)
    same = next((i for i, (a, b) in enumerate(zip(whole, start)) if a != b), min(len(whole), len(start)))
    return torch.tensor(whole), same


def main():
    args = argparse.ArgumentParser()
    args.add_argument("pack", type=Path)
    args.add_argument("prompts", type=Path)
    args.add_argument("out", type=Path)
    args.add_argument("--only", help="name of one prompt")
    args.add_argument("--parts", action="store_true", help="save the parts of layers 0, 1, and 3")
    args = args.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    pack = load_pack(args.pack.resolve())
    config = Qwen4MoeTextConfig(**json.loads((args.pack / "config.json").read_text())["text_config"])
    tokenizer = AutoTokenizer.from_pretrained(args.pack)
    for path in sorted(args.prompts.glob("*.json")):
        if args.only and path.stem != args.only:
            continue
        tokens, start = encode_chat(tokenizer, json.loads(path.read_text()))
        out = run_layers(
            config,
            pack.tensor,
            "model.language_model.",
            tokens,
            last=min(len(tokens), 512),
            hidden=len(tokens) <= 512,
            parts=(0, 1, 3) if args.parts else (),
            ngram_rows=ngram_reader(pack),
        )
        first = max(start, len(tokens) - 512 + 1)
        logits = out["logits"][first - 1 - len(tokens) : -1]
        loss = torch.nn.functional.cross_entropy(logits, tokens[first:]).item()
        out["tokens"] = tokens.to(torch.uint32)
        out["reply_start"] = torch.tensor([start], dtype=torch.uint32)
        save_file({k: v.contiguous() for k, v in out.items()}, args.out / f"{path.stem}.safetensors")
        print(f"\n{path.stem}: {len(tokens)} tokens, reply {len(tokens) - start}, log-loss {loss:.3f}", flush=True)


if __name__ == "__main__":
    main()
