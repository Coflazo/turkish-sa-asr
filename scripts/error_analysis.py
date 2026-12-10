"""Split each system's word errors by the Turkish phenomenon behind them.

    python scripts/fetch_refs.py
    python scripts/error_analysis.py [--refs refs] [--out results/error_analysis.json]

Words are compared after tr-norm-v1, so casing, punctuation and number format are already out. Each substituted word
pair goes into the first class it fits:

* letters: the two words match once ç ğ ı ö ş ü are folded to c g i o s u, so the error is a dotted or dotless i, or
  another Turkish letter.
* suffix: the words share a stem (a common start of at least 4 letters and at least half the shorter word) and differ
  in the ending, which in Turkish is usually a case, person or tense suffix.
* other: any other substitution.

Deleted and inserted words are counted on their own. Compound spacing ("yurt dışı" against "yurtdışı") is measured
apart: it is how many errors go away when both sides join two words the other side writes as one, so it overlaps the
classes above. Every count is a share of the reference words, so the classes add up to the WER.

lowercase_outputs counts outputs of more than three words with no capital letter and no punctuation at all, a
transcript style none of the test sets uses.
"""

import argparse
import gzip
import json
from pathlib import Path

import jiwer

from tsa.eval.metrics import join_compounds
from tsa.text.normalize import normalize

ROOT = Path(__file__).resolve().parents[1]
SETS = ("fleurs_tr_test", "cv17_tr_test", "worldspeech_tr_heldout", "mediaspeech_tr")
FOLD = str.maketrans("çğıöşü", "cgiosu")
CLASSES = ("letters", "suffix", "other", "deleted", "inserted")


def kind(ref, hyp):
    if ref.translate(FOLD) == hyp.translate(FOLD):
        return "letters"
    n = 0
    while n < min(len(ref), len(hyp)) and ref[n] == hyp[n]:
        n += 1
    return "suffix" if n >= 4 and n >= min(len(ref), len(hyp)) / 2 else "other"


def count(refs, hyps):
    """Return {class: errors} plus ref_words and compound, over aligned utterance pairs after tr-norm-v1."""
    out = dict.fromkeys(CLASSES, 0) | {"ref_words": 0, "compound": 0}
    for ref, hyp in zip(refs, hyps, strict=True):
        r, h = normalize(ref).split(), normalize(hyp).split()
        out["ref_words"] += len(r)
        if not r:
            out["inserted"] += len(h)
            continue
        if not h:
            out["deleted"] += len(r)
            continue
        words = jiwer.process_words(" ".join(r), " ".join(h))
        for chunk in words.alignments[0]:
            if chunk.type == "substitute":
                for i, j in zip(
                    range(chunk.ref_start_idx, chunk.ref_end_idx),
                    range(chunk.hyp_start_idx, chunk.hyp_end_idx),
                    strict=True,
                ):
                    out[kind(r[i], h[j])] += 1
            elif chunk.type == "delete":
                out["deleted"] += chunk.ref_end_idx - chunk.ref_start_idx
            elif chunk.type == "insert":
                out["inserted"] += chunk.hyp_end_idx - chunk.hyp_start_idx
        errors = words.substitutions + words.deletions + words.insertions
        jr, jh = join_compounds(r, h), join_compounds(h, r)
        joined = jiwer.process_words(" ".join(jr), " ".join(jh))
        out["compound"] += errors - (joined.substitutions + joined.deletions + joined.insertions)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", default="refs")
    ap.add_argument("--out", default=str(ROOT / "results/error_analysis.json"))
    args = ap.parse_args()
    result = {"normalizer": "tr-norm-v1", "unit": "errors per 100 reference words", "sets": {}, "all_sets": {}}
    totals = {}
    for name in SETS:
        refs = json.loads((Path(args.refs) / f"{name}.json").read_text(encoding="utf-8"))["refs"]
        with gzip.open(ROOT / "results/hyps" / f"{name}.json.gz", "rt", encoding="utf-8") as f:
            hyps = json.load(f)
        ids = sorted(refs)
        result["sets"][name] = {}
        for system, h in sorted(hyps.items()):
            c = count([refs[i] for i in ids], [h[i] for i in ids])
            t = totals.setdefault(system, dict.fromkeys(c, 0))
            for k, v in c.items():
                t[k] += v
            result["sets"][name][system] = rates(c) | {"lowercase_outputs": sum(map(lowercase, h.values()))}
    result["all_sets"] = {s: rates(c) for s, c in totals.items()}
    Path(args.out).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    for s, r in result["all_sets"].items():
        print(s.ljust(22), "  ".join(f"{k} {r[k]:.2f}" for k in (*CLASSES, "wer", "compound")))


def lowercase(text):
    return len(text.split()) > 3 and not any(c.isupper() or c in ".,'’?" for c in text)


def rates(c):
    out = {k: round(100 * c[k] / c["ref_words"], 2) for k in (*CLASSES, "compound")}
    out["wer"] = round(100 * sum(c[k] for k in CLASSES) / c["ref_words"], 2)
    out["ref_words"] = c["ref_words"]
    return out


if __name__ == "__main__":
    assert (
        kind("ışık", "işik") == "letters" and kind("evlerinde", "evlerde") == "suffix" and kind("ev", "at") == "other"
    )
    main()
