"""Per-utterance analyses behind the paper's figures, written to results/paper_analysis.json.

    python scripts/fetch_refs.py
    python paper/analysis.py [--speakers SPEAKERS.json] [--refs refs]

It reads the same references, hypotheses and blocks as scripts/score_sealed.py. Only aggregates are written: counts,
rates and histograms. No reference text and no speaker number leaves refs/. Without --speakers (the output of
scripts/cv17_speakers.py) the Common Voice blocks fall back to single utterances and the file says so.

For every set it records:

* the length of each reference in words after tr-norm-v1, and how many utterances each resampling block holds;
* each system's WER under four normalizers: none (whitespace only), a generic one (NFKC, Python's default
  lowercasing, punctuation removed), tr-norm-v1 and tr-norm-v2;
* how many utterances each of our models gets right more often, as often or less often than whisper-large-v3,
  counted in word errors under tr-norm-v1;
* WER by reference length;
* the block bootstrap of each of our models against whisper-large-v3, as a histogram of the resampled differences.
  Its interval must equal the one in results/sealed_v4.json, or the script stops.

The parliament set also gets its WER per session.
"""

import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path

import jiwer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from score_sealed import BASE, NAMES, SETS, load_set, pts  # noqa: E402

from tsa.eval.metrics import paired_bootstrap, score  # noqa: E402
from tsa.text.normalize import normalize  # noqa: E402

OUT = ROOT / "results/paper_analysis.json"
SYSTEMS = ("whisper-large-v3", "kashgari-large-v1.0", "bitig-large-v1.0")
LENGTH_BINS = [(1, 5), (6, 10), (11, 15), (16, 20), (21, 30), (31, None)]
BLOCK_BINS = [(1, 1), (2, 2), (3, 3), (4, 5), (6, 10), (11, 50), (51, None)]
BIN = 0.05  # histogram width of the bootstrap differences, in WER points


def generic(text):
    """What a normalizer with no Turkish rules does: Python lowercases I to i and İ to i plus a combining dot."""
    text = unicodedata.normalize("NFKC", text).lower()
    return " ".join(re.sub(r"[^\w\s]", " ", text).split())


def wer_under(refs, hyps, how):
    if how in ("tr-norm-v1", "tr-norm-v2"):
        return pts(score(refs, hyps, version=how)["wer"])
    clean = generic if how == "generic" else (lambda t: t)
    return pts(score([clean(r) for r in refs], [clean(h) for h in hyps], normalize=False)["wer"])


def errors(ref, hyp):
    """(word errors, reference words) under tr-norm-v1, as paired_bootstrap counts them."""
    ref, hyp = normalize(ref), normalize(hyp)
    if not ref:
        return len(hyp.split()), 0
    o = jiwer.process_words(ref, hyp)
    return o.substitutions + o.deletions + o.insertions, len(ref.split())


def binned(values, bins):
    return [{"lo": lo, "hi": hi, "n": sum(lo <= v and (hi is None or v <= hi) for v in values)} for lo, hi in bins]


def histogram(draws):
    lo = int((min(draws) * 100) // BIN)
    counts = {}
    for d in draws:
        k = int((d * 100) // BIN) - lo
        counts[k] = counts.get(k, 0) + 1
    return {"start": round(lo * BIN, 2), "width": BIN, "counts": [counts.get(k, 0) for k in range(max(counts) + 1)]}


def analyse(name, refs_dir, speakers, published):
    ids, refs, hyps, blocks = load_set(name, refs_dir, speakers)
    r = [refs[i] for i in ids]
    h = {s: [hyps[s][i] for i in ids] for s in SYSTEMS}
    b = [blocks[i] for i in ids] if blocks else None
    e = {s: [errors(x, y) for x, y in zip(r, h[s], strict=True)] for s in SYSTEMS}
    length = [n for _, n in e["whisper-large-v3"]]
    sizes = {}
    for key in b or range(len(ids)):
        sizes[key] = sizes.get(key, 0) + 1
    row = {
        "utterances": len(ids),
        "blocks": "utterance" if b is None else "as in docs/protocol.md",
        "n_blocks": len(sizes),
        "ref_words": {"total": sum(length), "median": sorted(length)[len(length) // 2], "max": max(length)},
        "length_hist": binned(length, LENGTH_BINS),
        "block_size_hist": binned(list(sizes.values()), BLOCK_BINS),
        "wer_by_normalizer": {
            s: {how: wer_under(r, h[s], how) for how in ("none", "generic", "tr-norm-v1", "tr-norm-v2")}
            for s in SYSTEMS
        },
        "wer_by_length": {},
        "outcomes": {},
        "bootstrap": {},
    }
    for lo, hi in LENGTH_BINS:
        idx = [i for i, n in enumerate(length) if lo <= n and (hi is None or n <= hi)]
        words = sum(length[i] for i in idx)
        row["wer_by_length"][f"{lo}-{hi or ''}"] = {
            "n": len(idx),
            "ref_words": words,
            **{s: pts(sum(e[s][i][0] for i in idx) / words) if words else None for s in SYSTEMS},
        }
    for m, label in NAMES.items():
        diff = [ours[0] - base[0] for ours, base in zip(e[m], e["whisper-large-v3"], strict=True)]
        row["outcomes"][m] = {
            "fewer_errors": sum(d < 0 for d in diff),
            "same": sum(d == 0 for d in diff),
            "more_errors": sum(d > 0 for d in diff),
        }
        sealed = published["sets"][name]["comparisons"][label][BASE]["tr-norm-v1"]["block"]
        boot = paired_bootstrap(r, h["whisper-large-v3"], h[m], resamples=sealed["resamples"], clusters=b, draws=True)
        ci = [pts(x) for x in boot["ci95"]]
        if b is not None and ci != sealed["ci95"]:
            sys.exit(f"{name} {m}: bootstrap interval {ci} differs from results/sealed_v4.json {sealed['ci95']}")
        row["bootstrap"][m] = {"diff": pts(boot["diff"]), "ci95": ci, **histogram(boot["draws"])}
    if name.startswith("worldspeech"):
        order = sorted(set(b))
        row["wer_by_session"] = [
            {
                "session": order.index(key) + 1,
                "n": sum(k == key for k in b),
                **{
                    s: pts(
                        sum(e[s][i][0] for i, k in enumerate(b) if k == key)
                        / sum(e[s][i][1] for i, k in enumerate(b) if k == key)
                    )
                    for s in SYSTEMS
                },
            }
            for key in order
        ]
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", default="refs")
    ap.add_argument("--speakers", help="output of scripts/cv17_speakers.py")
    args = ap.parse_args()
    speakers = json.loads(Path(args.speakers).read_text(encoding="utf-8")) if args.speakers else None
    published = json.loads((ROOT / "results/sealed_v4.json").read_text(encoding="utf-8"))
    out = {
        "normalizer": "tr-norm-v1 unless a field names another",
        "unit": "WER in points; counts of utterances",
        "sets": {name: analyse(name, args.refs, speakers, published) for name in SETS},
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
