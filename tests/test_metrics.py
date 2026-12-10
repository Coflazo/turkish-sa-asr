import pytest

from tsa.eval.metrics import score, utt_errors


def test_perfect_hypothesis_scores_zero():
    result = score(["bir iki üç"], ["bir iki üç"])
    assert result["wer"] == 0.0
    assert result["cer"] == 0.0


def test_one_substitution_in_three_words():
    result = score(["bir iki üç"], ["bir beş üç"])
    assert result["wer"] == pytest.approx(1 / 3)
    assert (result["substitutions"], result["deletions"], result["insertions"]) == (1, 0, 0)


def test_corpus_wer_pools_errors_while_macro_wer_averages_utterances():
    # some benchmarks report macro WER, so we report both
    result = score(["a b c d", "e"], ["a b c d", "x"])
    assert result["wer"] == pytest.approx(1 / 5)
    assert result["macro_wer"] == pytest.approx(0.5)


def test_normalization_removes_formatting_differences():
    ref, hyp = ["İstanbul'da 2024 yılında"], ["istanbulda iki bin yirmi dört yılında"]
    assert score(ref, hyp)["wer"] == 0.0
    assert score(ref, hyp, normalize=False)["wer"] > 0.0


def test_cer_counts_single_character_error():
    assert score(["kitap"], ["kitab"])["cer"] == pytest.approx(1 / 5)


def test_hallucination_on_empty_reference_counts_as_insertions():
    result = score(["a b", ""], ["a b", "x y"])
    assert result["insertions"] == 2
    assert result["wer"] == pytest.approx(1.0)
    assert result["n_utts"] == 2


def test_mismatched_lengths_raise():
    with pytest.raises(ValueError):
        score(["a"], ["a", "b"])


def test_empty_hypothesis_counts_as_deletions():
    result = score(["bir iki"], [""])
    assert result["deletions"] == 2
    assert result["wer"] == pytest.approx(1.0)


def test_utt_errors_normalizes_and_handles_empty_reference():
    assert utt_errors("Bir, İKİ!", "bir iki") == (0.0, 0.0)
    assert utt_errors("bir iki", "bir") == (pytest.approx(0.5714, abs=1e-4), 0.5)
    assert utt_errors("", "gürültü") == (None, None)


def test_paired_bootstrap_on_a_constant_gap_has_a_point_interval():
    from tsa.eval.metrics import paired_bootstrap

    refs = ["bir iki üç dört"] * 20
    res = paired_bootstrap(refs, refs, ["bir iki üç beş"] * 20, resamples=200)
    assert res["wer_a"] == 0 and res["diff"] == 0.25
    assert res["ci95"] == [0.25, 0.25] and res["share_a_better"] == 1.0


def test_clustered_bootstrap_resamples_whole_sentences():
    from tsa.eval.metrics import paired_bootstrap

    # sentence x is read 3 times and b errs on all reads, sentence y is read once and both get it right
    refs = ["bir iki"] * 3 + ["üç dört"]
    b = ["bir beş"] * 3 + ["üç dört"]
    res = paired_bootstrap(refs, refs, b, resamples=2000, clusters=["x", "x", "x", "y"])
    # resampling sentences, a draw holds either all three reads of x or none: the gap is 0, 3/8 or 1/2 of the words
    assert res["ci95"][0] == 0.0 and res["ci95"][1] == 0.5
    assert res["n_clusters"] == 2


def test_bootstrap_draws_are_the_sorted_differences_behind_the_interval():
    from tsa.eval.metrics import paired_bootstrap

    refs = ["bir iki"] * 3 + ["üç dört"]
    b = ["bir beş"] * 3 + ["üç dört"]
    plain = paired_bootstrap(refs, refs, b, resamples=500, clusters=["x", "x", "x", "y"])
    res = paired_bootstrap(refs, refs, b, resamples=500, clusters=["x", "x", "x", "y"], draws=True)
    d = res.pop("draws")
    assert res == plain and len(d) == 500 and d == sorted(d)
    assert set(d) <= {0.0, 3 / 8, 0.5} and res["ci95"] == [d[12], d[487]]


def test_join_compounds_merges_only_where_the_other_side_has_the_joined_word():
    from tsa.eval.metrics import join_compounds

    assert join_compounds("yurt dışına gitti".split(), "yurtdışına gitti".split()) == ["yurtdışına", "gitti"]
    # "o da" stays apart when the other side does not hold "oda", and "o" on the other side also blocks a merge
    assert join_compounds("o da geldi".split(), "o da geldi".split()) == ["o", "da", "geldi"]
    assert join_compounds("o da".split(), "o oda".split()) == ["o", "da"]


def test_paired_bootstrap_reproduces_the_fleurs_headline_under_v1_and_v2():
    import gzip
    import json
    from pathlib import Path

    import pytest

    from tsa.eval.metrics import paired_bootstrap
    from tsa.text.normalize import normalize

    root = Path(__file__).parents[1]
    refs_file = root / "refs/fleurs_tr_test.json"
    if not refs_file.exists():
        pytest.skip("run scripts/fetch_refs.py first")
    refs = json.loads(refs_file.read_text(encoding="utf-8"))["refs"]
    hyps = json.load(gzip.open(root / "results/hyps/fleurs_tr_test.json.gz", "rt", encoding="utf-8"))
    ids = sorted(refs)
    r, a, b = (
        [refs[i] for i in ids],
        [hyps["whisper-large-v3"][i] for i in ids],
        [hyps["kashgari-large-v1.0"][i] for i in ids],
    )
    sentences = [normalize(x) for x in r]
    v1 = paired_bootstrap(r, a, b, clusters=sentences)
    assert v1 == paired_bootstrap(r, a, b, clusters=sentences, version="tr-norm-v1")
    assert round(100 * v1["wer_a"], 2) == 6.05 and round(100 * v1["wer_b"], 2) == 4.53
    assert round(100 * v1["diff"], 2) == -1.53 and [round(100 * x, 2) for x in v1["ci95"]] == [-1.98, -1.09]
    v2 = paired_bootstrap(r, a, b, clusters=sentences, version="tr-norm-v2")
    assert round(100 * v2["wer_a"], 2) == 5.96 and round(100 * v2["wer_b"], 2) == 4.49
