import pandas as pd

from orgmemory.ingest.split import assign, clusters, guard, near_dup_pairs, split_groups

# docs a..f; groups g1 (a, b), g2 (c), g3 (d), g4 (e), g5 (f); c is a near copy of a
THREADS = pd.DataFrame(
    {
        "doc_id": list("abcdef"),
        "thread_id": ["a", "a", "c", "d", "e", "f"],
        "group_id": ["g1", "g1", "g2", "g3", "g4", "g5"],
        "link_rule": [None, "quote", None, None, None, None],
    }
)
NBRS = pd.DataFrame(
    {
        "doc_id": list("abcdef"),
        "neighbour_ids": [[], ["a"], ["a", "b"], ["c"], [], ["e"]],
        "similarity": [[], [0.5], [0.95, 0.4], [0.3], [], [0.97]],
    }
)
WORDS = pd.Series([40, 40, 40, 40, 40, 10], index=list("abcdef"))


def test_near_duplicates_need_high_similarity_and_long_texts():
    pairs = near_dup_pairs(NBRS, WORDS)
    assert list(map(tuple, pairs.to_numpy())) == [("c", "a")]  # f-e is similar but f is too short


def test_groups_joined_by_a_near_duplicate_share_unit_and_split():
    pairs = near_dup_pairs(NBRS, WORDS)
    strata = {s: {"train": 0.5, "val": 0.25, "test": 0.25} for s in ("change_candidate", "other")}
    for seed in range(20):
        t = split_groups(THREADS, pairs, {"g3"}, strata, seed).set_index("group_id")
        assert t.unit_id["g1"] == t.unit_id["g2"] != t.unit_id["g3"]
        assert t.split["g1"] == t.split["g2"]
        assert t.flagged["g3"] and not t.flagged["g1"]


def test_assign_hits_message_shares_and_is_deterministic():
    sizes = pd.Series(1, index=[f"u{i:03d}" for i in range(1000)])
    shares = {"train": 0.8, "val": 0.1, "test": 0.1}
    a = assign(sizes, shares, 42)
    assert a.value_counts().to_dict() == {"train": 800, "val": 100, "test": 100}
    assert a.sort_index().equals(assign(sizes.sample(frac=1.0, random_state=1), shares, 42).sort_index())


def test_clusters_and_guard():
    pairs = near_dup_pairs(NBRS, WORDS)
    dup = clusters(THREADS.doc_id, pairs).set_index("doc_id")
    assert dup.cluster_id["c"] == dup.cluster_id["a"] == "a" and dup["size"]["c"] == 2
    removed = guard(["d"], THREADS, NBRS, clusters(THREADS.doc_id, pairs))
    assert removed == {"d", "c", "a"}  # its neighbour c, and c's near copy a
    removed = guard(["a"], THREADS, NBRS, clusters(THREADS.doc_id, pairs))
    assert removed == {"a", "b", "c"}  # same thread and group (b), near copy and later neighbour (c)


def test_forward_copies_are_paired_but_shared_boilerplate_is_not():
    from orgmemory.ingest.split import forward_pairs

    letterhead = "Kathleen M. Dybala Credit First Suisse Boston"
    news = " ".join(f"word{i}" for i in range(80))
    fwd = {"a": f"From: X\n{news}", "b": f"From: Y\n{news}"}
    # 20 unrelated forwards that share only a letterhead line
    fwd |= {f"n{i:02d}": f"{' '.join(f'u{i}x{j}' for j in range(10))}\n{letterhead}" for i in range(20)}
    pairs = forward_pairs(fwd)
    assert list(map(tuple, pairs.to_numpy())) == [("a", "b")]
