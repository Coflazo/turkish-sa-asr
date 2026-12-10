"""Corpus WER and CER (errors pooled over all words), plus macro WER (the mean of each utterance's WER).

Corpus WER is the main number. Macro WER is only there to compare with benchmarks that report it. Utterances whose
normalized reference is empty still count: every hypothesis word on them is an insertion, so text made up on silence
is penalised.
"""

import jiwer

from tsa.text.normalize import VERSION
from tsa.text.normalize import normalize as tr_normalize


def score(refs: list[str], hyps: list[str], normalize: bool = True, version: str = VERSION) -> dict:
    if len(refs) != len(hyps):
        raise ValueError(f"{len(refs)} references vs {len(hyps)} hypotheses")
    clean = (lambda t: tr_normalize(t, version)) if normalize else (lambda t: " ".join(t.split()))
    refs, hyps = [clean(r) for r in refs], [clean(h) for h in hyps]

    scored = [(r, h) for r, h in zip(refs, hyps, strict=True) if r]
    empty_ref_hyps = [h for r, h in zip(refs, hyps, strict=True) if not r]
    subs = dels = ins = ref_words = char_errors = ref_chars = 0
    per_utt = []
    if scored:
        r, h = map(list, zip(*scored, strict=True))
        words = jiwer.process_words(r, h)
        subs, dels, ins = words.substitutions, words.deletions, words.insertions
        ref_words = words.hits + subs + dels
        chars = jiwer.process_characters(r, h)
        char_errors = chars.substitutions + chars.deletions + chars.insertions
        ref_chars = chars.hits + chars.substitutions + chars.deletions
        per_utt = [jiwer.wer(a, b) for a, b in scored]
    ins += sum(len(h.split()) for h in empty_ref_hyps)
    char_errors += sum(len(h) for h in empty_ref_hyps)

    nan = float("nan")
    return {
        "wer": (subs + dels + ins) / ref_words if ref_words else nan,
        "cer": char_errors / ref_chars if ref_chars else nan,
        "macro_wer": sum(per_utt) / len(per_utt) if per_utt else nan,
        "substitutions": subs,
        "deletions": dels,
        "insertions": ins,
        "ref_words": ref_words,
        "n_utts": len(refs),
        "normalizer": version if normalize else "whitespace-only",
    }


def utt_errors(ref: str, hyp: str) -> tuple:
    """(CER, WER) of one utterance after tr-norm-v1, rounded to 4 places, or (None, None) if the reference is empty."""
    ref, hyp = tr_normalize(ref or ""), tr_normalize(hyp or "")
    if not ref:
        return None, None
    return round(jiwer.cer(ref, hyp), 4), round(jiwer.wer(ref, hyp), 4)


def paired_bootstrap(refs, hyps_a, hyps_b, resamples=10_000, seed=0, clusters=None, version="tr-norm-v1", draws=False):
    """Paired bootstrap over utterances of corpus WER(b) minus WER(a) after the normalizer `version` (tr-norm-v1
    unless given): the point difference, its 95% interval and the share of resamples where a has the lower WER.
    Both systems are scored on the same resampled utterances, so the interval reflects which sentences happen to be
    in a set of this size. clusters (one key per utterance) resamples whole clusters instead: FLEURS reads most
    sentences two or three times, and treating those reads as independent makes the interval too narrow, so FLEURS
    is resampled by sentence. draws=True also returns the sorted resampled differences, for plotting."""
    import random

    def counts(ref, hyp):
        ref, hyp = tr_normalize(ref, version), tr_normalize(hyp, version)
        if not ref:
            return len(hyp.split()), 0
        o = jiwer.process_words(ref, hyp)
        return o.substitutions + o.deletions + o.insertions, len(ref.split())

    a = [counts(r, h) for r, h in zip(refs, hyps_a, strict=True)]
    b = [counts(r, h) for r, h in zip(refs, hyps_b, strict=True)]

    def wer(c, idx):
        return sum(c[i][0] for i in idx) / sum(c[i][1] for i in idx)

    rng, n = random.Random(seed), len(refs)
    full = range(n)
    groups = {}
    for i, key in enumerate(clusters if clusters is not None else full):
        groups.setdefault(key, []).append(i)
    units = list(groups.values())

    def draw():
        return [i for _ in units for i in units[rng.randrange(len(units))]]

    diffs = sorted(wer(b, idx) - wer(a, idx) for idx in (draw() for _ in range(resamples)))
    out = {
        "utterances": n,
        "n_clusters": len(units),
        "resamples": resamples,
        "wer_a": wer(a, full),
        "wer_b": wer(b, full),
        "diff": wer(b, full) - wer(a, full),
        "ci95": [diffs[int(0.025 * resamples)], diffs[int(0.975 * resamples)]],
        "share_a_better": sum(d > 0 for d in diffs) / resamples,
    }
    return {**out, "draws": diffs} if draws else out


def join_compounds(words: list[str], other: list[str]) -> list[str]:
    """Merge two adjacent words into one where the other side writes them as that one word ("yurt dışına" ->
    "yurtdışına" when the other side has "yurtdışına"). Applied to both sides, it gives a WER that ignores compound
    spacing only: a diagnostic of how much error is spacing convention, never the scored metric (tr-norm-v1)."""
    vocab, out, i = set(other), [], 0
    while i < len(words):
        if i + 1 < len(words) and words[i] + words[i + 1] in vocab and words[i] not in vocab:
            out.append(words[i] + words[i + 1])
            i += 2
        else:
            out.append(words[i])
            i += 1
    return out
