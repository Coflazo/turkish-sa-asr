import random

from tsa.eval.testsets import TESTSETS, pick_subset


def test_pick_subset_is_independent_of_input_order():
    ids = [f"utt{i}" for i in range(500)]
    shuffled = ids[:]
    random.Random(1).shuffle(shuffled)
    assert pick_subset(ids, 50) == pick_subset(shuffled, 50)


def test_pick_subset_returns_exactly_n_distinct_ids():
    chosen = pick_subset([f"utt{i}" for i in range(500)], 50)
    assert len(chosen) == len(set(chosen)) == 50


def test_pick_subset_keeps_everything_when_n_is_none_or_large():
    ids = ["b", "a", "c"]
    assert sorted(pick_subset(ids, None)) == ["a", "b", "c"]
    assert sorted(pick_subset(ids, 10)) == ["a", "b", "c"]


def test_every_testset_pins_a_revision_and_names_its_text_column():
    # unpinned datasets can change under us and silently move every number
    assert TESTSETS
    for name, spec in TESTSETS.items():
        assert spec["revision"], name
        assert spec["text"], name


def test_pick_subset_output_is_frozen_for_sealed_sets():
    # sealed test subsets must never move: the faster implementation must equal the original full sort
    import hashlib

    ids = [f"common_voice_tr_{i}.mp3" for i in range(5000)]
    original = sorted(set(ids), key=lambda i: hashlib.sha1(str(i).encode()).hexdigest())[:2000]
    assert pick_subset(ids, 2000) == original


def test_ranked_sessions_are_deterministic_whole_sessions():
    from tsa.eval.testsets import ranked_sessions

    rows = [f"https://youtu.be/v{i % 40}" for i in range(4000)]  # 40 sessions, 100 clips each, shuffled order
    held = ranked_sessions(rows, 0, 10)
    assert len(held) == 10 and held == ranked_sessions(list(reversed(rows)), 0, 10)
    assert set(held) <= set(rows)
