"""Download the reference transcripts of the four test sets from their pinned dataset commits.

    python scripts/fetch_refs.py [OUT_DIR]

We publish our hypotheses but not the references, so each source's own licence and terms stay in charge of its text.
This reads only the id, text and session columns of each parquet file, a few MB in all, and checks that the hash
picked subset gives exactly the utterances in results/hyps. Output: OUT_DIR/<set>.json (default refs/), which git
ignores.
"""

import gzip
import json
import os
import sys
from pathlib import Path

from tsa.eval.testsets import TESTSETS, pick_subset, ranked_sessions

ROOT = Path(__file__).resolve().parents[1]
SETS = ("fleurs_tr_test", "cv17_tr_test", "worldspeech_tr_heldout", "mediaspeech_tr")


def rows(spec):
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    # Sets without an id column are keyed by the audio file name, which sits inside the audio struct.
    cols = [spec["id"] or "audio.path", spec["text"]] + ([spec["session"]] if spec.get("session") else [])
    for pattern in spec["files"]:
        for path in sorted(fs.glob(f"datasets/{spec['repo']}@{spec['revision']}/{pattern}")):
            with fs.open(path) as f:
                yield from pq.read_table(f, columns=cols).to_pylist()


def fetch(name):
    spec = TESTSETS[name]
    data = list(rows(spec))
    # pyarrow names a nested leaf by its last part, so audio.path comes back as path.
    ids = [os.path.basename(str(r[spec["id"] or "path"])) for r in data]
    blocks = None
    if spec.get("session"):
        # Rank sessions over every row first, as the test set was made, then keep the held out ones.
        held = ranked_sessions([r[spec["session"]] for r in data], *spec["session_ranks"])
        rank = {s: i for i, s in enumerate(held)}
        keep = [i for i, r in zip(ids, data, strict=True) if r[spec["session"]] in rank]
        blocks = {i: rank[r[spec["session"]]] for i, r in zip(ids, data, strict=True) if r[spec["session"]] in rank}
    else:
        keep = ids
    chosen = set(pick_subset(keep, spec["n"]))
    refs = {i: r[spec["text"]] for i, r in zip(ids, data, strict=True) if i in chosen}
    with gzip.open(ROOT / "results/hyps" / f"{name}.json.gz", "rt", encoding="utf-8") as f:
        published = set(next(iter(json.load(f).values())))
    assert set(refs) == published, f"{name}: the picked subset differs from results/hyps"
    out = {"refs": refs}
    if blocks is not None:
        out["blocks"] = {i: blocks[i] for i in refs}
    return out


def main(out_dir="refs"):
    out = Path(out_dir)
    out.mkdir(exist_ok=True)
    for name in SETS:
        d = fetch(name)
        (out / f"{name}.json").write_text(json.dumps(d, ensure_ascii=False, indent=0), encoding="utf-8")
        print(name, len(d["refs"]), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:2])
