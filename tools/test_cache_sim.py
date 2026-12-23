from cache_sim import simulate

# One layer, two experts for each token. The cache holds 2 experts.
PROMPT = [[[0, 1]], [[0, 2]]]
REPLY = [[[0, 1]], [[0, 3]], [[0, 1]]]


def test_lru_counts():
    # The prompt loads 0, 1, 2 in one batch and keeps 1, 2.
    # Reply: 0 miss, 1 hit | 0 hit, 3 miss | 0 hit, 1 miss
    assert simulate(PROMPT, REPLY, size=2, rule="lru") == (3, 6)


def test_lfu_keeps_the_frequent_expert():
    # Counts after the prompt: 0 twice, 1 once, 2 once. The cache keeps 0 and 2.
    # Reply: 0 hit, 1 miss | 0 hit, 3 miss | 0 hit, 1 miss or hit by count
    hits, total = simulate(PROMPT, REPLY, size=2, rule="lfu")
    assert total == 6
    assert hits == 3


def test_full_cache_hits_after_first_use():
    assert simulate(PROMPT, REPLY, size=10, rule="lru") == (5, 6)
    assert simulate(PROMPT, REPLY, size=10, rule="lfu") == (5, 6)
