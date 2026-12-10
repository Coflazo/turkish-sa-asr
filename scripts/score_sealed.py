"""Score our published hypotheses against the references and reproduce the numbers in results/sealed_v4.json.

    python scripts/fetch_refs.py
    python scripts/score_sealed.py [--speakers refs/cv17_speakers.json] [--check]

For each test set it prints the WER of Kashgari, Bitig and whisper-large-v3, and the paired block bootstrap of each of
our models against whisper-large-v3 and of Kashgari against Bitig. The blocks follow docs/protocol.md: FLEURS by
sentence, Common Voice by speaker, parliament by session, MediaSpeech by speaker cluster. Without --speakers the
Common Voice intervals fall back to utterances and say so. --check exits 1 if any reproduced number differs from
results/sealed_v4.json.
"""

import argparse
import gzip
import json
import sys
from pathlib import Path

from tsa.eval.metrics import paired_bootstrap, score
from tsa.text.normalize import normalize

ROOT = Path(__file__).resolve().parents[1]
SETS = ("fleurs_tr_test", "cv17_tr_test", "worldspeech_tr_heldout", "mediaspeech_tr")
VERSIONS = ("tr-norm-v1", "tr-norm-v2")
# Names as they appear in results/sealed_v4.json.
NAMES = {"kashgari-large-v1.0": "Kashgari Large 1.0", "bitig-large-v1.0": "Bitig Large 1.0"}
BASE = "whisper-large-v3 (sealed run)"


def pts(x):
    return round(100 * x, 2)


def interval(refs, theirs, ours, blocks, version):
    """WER(ours) minus WER(theirs) with 10,000 resamples, or 100,000 when p lies within a factor of 2 of 0.05."""
    for n in (10_000, 100_000):
        r = paired_bootstrap(refs, theirs, ours, resamples=n, clusters=blocks, version=version)
        s = r["share_a_better"]
        p = max(2 * min(s, 1 - s), 1 / n)
        if not 0.025 <= p <= 0.10:
            break
    return {
        "units": r["n_clusters"],
        "resamples": n,
        "diff": pts(r["diff"]),
        "ci95": [pts(x) for x in r["ci95"]],
        "p": p,
    }


def compare(refs, theirs, ours, blocks):
    """Block interval under both normalizers, and the utterance interval beside it. Passes only if both block
    intervals lie wholly below zero."""
    out = {}
    for v in VERSIONS:
        out[v] = {"block": interval(refs, theirs, ours, blocks, v)}
        if blocks is not None:
            out[v]["utterance"] = interval(refs, theirs, ours, None, v)
    out["passes"] = all(out[v]["block"]["ci95"][1] < 0 for v in VERSIONS)
    out["p"] = max(out[v]["block"]["p"] for v in VERSIONS)
    return out


def load_set(name, refs_dir, speakers):
    with gzip.open(ROOT / "results/hyps" / f"{name}.json.gz", "rt", encoding="utf-8") as f:
        hyps = json.load(f)
    fetched = json.loads((Path(refs_dir) / f"{name}.json").read_text(encoding="utf-8"))
    refs = fetched["refs"]
    ids = sorted(refs)
    if name.startswith("fleurs"):
        # FLEURS reads most sentences two or three times, so the sentence is the block.
        blocks = {i: normalize(refs[i]) for i in ids}
    elif name.startswith("cv17"):
        blocks = speakers
    elif name.startswith("worldspeech"):
        blocks = fetched["blocks"]
    else:
        blocks = json.loads((ROOT / "results/blocks/mediaspeech_tr.json").read_text(encoding="utf-8"))
    return ids, refs, hyps, blocks


def run_set(name, refs_dir, speakers):
    ids, refs, hyps, blocks = load_set(name, refs_dir, speakers)
    r = [refs[i] for i in ids]
    h = {sys_: [hyps[sys_][i] for i in ids] for sys_ in hyps}
    b = [blocks[i] for i in ids] if blocks else None
    row = {"utterances": len(ids), "block": "utterance" if b is None else "as in docs/protocol.md", "wer": {}}
    for sys_ in hyps:
        row["wer"][sys_] = {v: pts(score(r, h[sys_], version=v)["wer"]) for v in VERSIONS}
    row["vs_whisper"] = {m: compare(r, h["whisper-large-v3"], h[m], b) for m in NAMES}
    row["kashgari_minus_bitig"] = compare(r, h["bitig-large-v1.0"], h["kashgari-large-v1.0"], b)
    return row


def check(name, row, published):
    """Return the reproduced numbers that differ from results/sealed_v4.json."""
    pub, bad = published["sets"][name], []
    for m, label in NAMES.items():
        for v in VERSIONS:
            if row["wer"][m][v] != pub["wer"][label][v]:
                bad.append(f"{name} {m} WER {v}: {row['wer'][m][v]} vs {pub['wer'][label][v]}")
            if row["block"] == "utterance":
                continue
            ours, theirs = row["vs_whisper"][m][v]["block"], pub["comparisons"][label][BASE][v]["block"]
            if ours != theirs:
                bad.append(f"{name} {m} vs whisper-large-v3 {v}: {ours} vs {theirs}")
    if row["block"] != "utterance" and row["kashgari_minus_bitig"] != pub["kashgari_minus_bitig"]:
        bad.append(f"{name} Kashgari minus Bitig differs")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", default="refs")
    ap.add_argument("--speakers", help="output of scripts/cv17_speakers.py")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    speakers = json.loads(Path(args.speakers).read_text(encoding="utf-8")) if args.speakers else None
    published = json.loads((ROOT / "results/sealed_v4.json").read_text(encoding="utf-8"))
    bad = []
    for name in SETS:
        row = run_set(name, args.refs, speakers)
        wer = "  ".join(f"{m} {row['wer'][m]['tr-norm-v1']:.2f}" for m in row["wer"])
        print(f"{name} ({row['utterances']} utterances, blocks: {row['block']})\n  WER  {wer}")
        for m in NAMES:
            c = row["vs_whisper"][m]["tr-norm-v1"]["block"]
            print(f"  {m} minus whisper-large-v3: {c['diff']:+.2f} [{c['ci95'][0]:+.2f}, {c['ci95'][1]:+.2f}]")
        c = row["kashgari_minus_bitig"]["tr-norm-v1"]["block"]
        print(f"  kashgari minus bitig: {c['diff']:+.2f} [{c['ci95'][0]:+.2f}, {c['ci95'][1]:+.2f}]", flush=True)
        bad += check(name, row, published)
    if args.check:
        print("\n".join(bad) or "every reproduced number matches results/sealed_v4.json")
        sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
