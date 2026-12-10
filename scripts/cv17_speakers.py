"""Speaker blocks for the Common Voice test set, built from Common Voice's own clip tables.

    python scripts/cv17_speakers.py OUT.json TSV [TSV ...]

TSV is validated.tsv, other.tsv and invalidated.tsv from a Turkish Common Voice release you download yourself from
Mozilla (we used 27.0, which holds every 17.0 test clip). Common Voice's terms forbid trying to identify speakers and
sharing the data again, so we ship neither the client ids nor this index. The script only groups clips: each test clip
gets its speaker's number in first seen order, and the client id never leaves the TSV.
"""

import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def speaker_index(rows, files):
    """rows: (path, client_id) pairs. Returns {path: speaker number} for the paths in files."""
    ids, out = {}, {}
    for path, client in rows:
        if path in files and path not in out:
            out[path] = ids.setdefault(client, len(ids))
    return out


def tsv_rows(path):
    with open(path, encoding="utf-8") as f:
        head = f.readline().rstrip("\n").split("\t")
        p, c = head.index("path"), head.index("client_id")
        for line in f:
            x = line.rstrip("\n").split("\t")
            if len(x) > max(p, c):
                yield x[p], x[c]


def main(out, *tsvs):
    with gzip.open(ROOT / "results/hyps/cv17_tr_test.json.gz", "rt", encoding="utf-8") as f:
        files = set(next(iter(json.load(f).values())))
    index = speaker_index((r for t in tsvs for r in tsv_rows(t)), files)
    missing = len(files) - len(index)
    assert not missing, f"{missing} test clips are not in these tables"
    Path(out).write_text(json.dumps(index, indent=0, sort_keys=True), encoding="utf-8")
    print(f"{len(index)} clips, {len(set(index.values()))} speakers")


if __name__ == "__main__":
    assert speaker_index([("a", "x"), ("b", "y"), ("c", "x"), ("z", "y")], {"a", "b", "c"}) == {"a": 0, "b": 1, "c": 0}
    main(*sys.argv[1:])
