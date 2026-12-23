"""Simulate the expert cache with the routes of the reference output.

    python tools/cache_sim.py .tmp/reference --cache-gb 1.5 5.6
"""

import argparse
import heapq
import statistics
from pathlib import Path

EXPERT_BYTES = 860_160
BATCH = 512
DECAY = 0.99  # for each reply token or prompt batch


def simulate(prompt, reply, size, rule):
    """Return (hits, requests) of the reply. Routes have the order [token][layer][expert]."""
    cache, rank, heap = set(), {}, []
    clock = hits = total = 0

    def use(step, layer, experts, measure):
        nonlocal hits, total, clock
        wanted = {(layer, e) for e in experts}
        for key in sorted(wanted):
            clock += 1
            # New uses get a larger weight, so the order of the other experts does not change.
            uses = rank.get(key, (0.0, 0))[0] + experts[key[1]] / DECAY**step
            rank[key] = (uses if rule == "lfu" else 0.0, clock)
            if key in cache:
                heapq.heappush(heap, (rank[key], key))
        if measure:
            hits += len(wanted & cache)
            total += len(wanted)
        for key in sorted(wanted - cache):
            while len(cache) >= size:
                old, victim = heapq.heappop(heap)
                if victim in cache and rank[victim] == old:
                    cache.remove(victim)
            cache.add(key)
            heapq.heappush(heap, (rank[key], key))

    step = 0
    for start in range(0, len(prompt), BATCH):
        batch = prompt[start : start + BATCH]
        step += 1
        for layer in range(len(batch[0])):
            uses = {}
            for token in batch:
                for e in token[layer]:
                    uses[e] = uses.get(e, 0) + 1
            use(step, layer, uses, False)
    for token in reply:
        step += 1
        for layer, experts in enumerate(token):
            use(step, layer, {e: 1 for e in experts}, True)
    return hits, total


def tokens_per_second(hit_rate):
    """The speed model of the spec, section 6."""
    return 1000 / (90 + 43 + 20 + 320 * (1 - hit_rate) * 0.83)


def main():
    from safetensors.numpy import load_file

    args = argparse.ArgumentParser()
    args.add_argument("reference", type=Path)
    args.add_argument("--cache-gb", type=float, nargs="+", default=[1.5, 5.6])
    args = args.parse_args()
    chats = {}
    for path in sorted(args.reference.glob("*.safetensors")):
        data = load_file(path)
        routes = data["routes"].transpose(1, 0, 2).tolist()
        start = int(data["reply_start"][0])
        chats[path.stem] = (routes[:start], routes[start:])
    for size in args.cache_gb:
        for rule in ("lru", "lfu"):
            rates = {}
            for name, (prompt, reply) in chats.items():
                hits, total = simulate(prompt, reply, int(size * 1e9 / EXPERT_BYTES), rule)
                rates[name] = hits / total
            median = statistics.median(rates.values())
            detail = " ".join(f"{n}={r:.1%}" for n, r in rates.items())
            print(f"{size} GB {rule}: median {median:.1%}, {tokens_per_second(median):.1f} tokens/s | {detail}")


if __name__ == "__main__":
    main()
