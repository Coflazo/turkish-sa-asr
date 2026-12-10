"""The test sets behind the published scores, each pinned to one dataset commit.

Every test set is sealed: never used for training, tuning or picking a checkpoint, and scored once per frozen model.
`n` fixes a subset by hash, so every machine scores the same clips. `None` means the whole split.
"""

import hashlib
import heapq

TESTSETS = {
    "fleurs_tr_test": {
        "repo": "google/fleurs",
        "revision": "70bb2e84b976b7e960aa89f1c648e09c59f894dd",
        "files": ["parquet-data/tr_tr/test-00000-of-00001.parquet"],
        "text": "raw_transcription",
        "id": "path",
        "n": None,
        "size": 743,
        "role": "test",
    },
    "fleurs_tr_dev": {
        "repo": "google/fleurs",
        "revision": "70bb2e84b976b7e960aa89f1c648e09c59f894dd",
        "files": ["parquet-data/tr_tr/validation-00000-of-00001.parquet"],
        "text": "raw_transcription",
        "id": "path",
        "n": None,
        "size": 338,
        "role": "dev",
    },
    # This copy of Common Voice 17 keeps Mozilla's official splits and fixes some transcripts upstream.
    "cv17_tr_test": {
        "repo": "ysdede/commonvoice_17_tr_fixed",
        "revision": "9d8a025f1ae7c5a2f5c43298c7c4910b03995a4b",
        "files": ["data/test-00000-of-00001.parquet"],
        "text": "transcription",
        "id": None,
        "n": 2000,
        "role": "test",
    },
    # Parliament speech. WorldSpeech splits its clips at random, so its own test split shares sessions with train.
    # We hold out 10 whole sessions instead (the lowest SHA1 of source_url over both splits) and take 1,000 clips
    # from them. The references are edited proceedings, not verbatim.
    "worldspeech_tr_heldout": {
        "repo": "disco-eth/WorldSpeech",
        "revision": "b76b85395039f50332fbc421f7c098ee2f2653d7",
        "files": ["data/tr_tr/test-*.parquet", "data/tr_tr/train-*.parquet"],
        "text": "human_transcript",
        "id": "segment_id",
        "n": 1000,
        "role": "test",
        "session": "source_url",
        "session_ranks": (0, 10),
    },
    # Broadcast media, a domain the models never saw in training.
    "mediaspeech_tr": {
        "repo": "ymoslem/MediaSpeech",
        "revision": "4008a968760f2187b0c5b2b2db965f1283433059",
        "files": ["tr/train-*.parquet"],
        "text": "sentence",
        "id": None,
        "n": 1000,
        "role": "test",
    },
}


def pick_subset(ids, n):
    """Rank ids by SHA1 and keep the first n, so the subset never depends on row order."""

    def rank(i):
        return hashlib.sha1(str(i).encode()).hexdigest()

    unique = set(ids)
    return sorted(unique, key=rank) if n is None else heapq.nsmallest(n, unique, key=rank)


def ranked_sessions(sessions, start, stop):
    """Sessions ranked start to stop by SHA1. Rank every session of the source before any filtering."""
    return pick_subset(sessions, stop)[start:]


def load_testset(name, sampling_rate=16000):
    """Yield {'id', 'audio' (float32 mono), 'ref', 'audio_s'} for one set, downloaded from the Hub."""
    import io

    import soundfile as sf
    from datasets import Audio, load_dataset

    try:
        from librosa import resample
    except ImportError:
        from math import gcd

        from scipy.signal import resample_poly

        def resample(audio, orig_sr, target_sr):
            g = gcd(orig_sr, target_sr)
            return resample_poly(audio, target_sr // g, orig_sr // g).astype("float32")

    spec = TESTSETS[name]
    files = [f"hf://datasets/{spec['repo']}@{spec['revision']}/{f}" for f in spec["files"]]
    ds = load_dataset("parquet", data_files=files, split="train").cast_column("audio", Audio(decode=False))
    ids = [
        row[spec["id"]] if spec["id"] else (row["audio"].get("path") or str(i))
        for i, row in enumerate(ds.select_columns([spec["id"]] if spec["id"] else ["audio"]))
    ]
    if spec.get("session"):
        # Keep whole held out sessions first, then sample clips from them.
        sessions = ds.select_columns([spec["session"]])[spec["session"]]
        held = set(ranked_sessions(sessions, *spec["session_ranks"]))
        ids = [i if s in held else None for i, s in zip(ids, sessions, strict=True)]
    keep = set(pick_subset([i for i in ids if i is not None], spec["n"]))
    for utt_id, row in zip(ids, ds, strict=True):
        if utt_id not in keep:
            continue
        audio, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32", always_2d=True)
        audio = audio.mean(axis=1)
        if sr != sampling_rate:
            audio = resample(audio, orig_sr=sr, target_sr=sampling_rate)
        yield {"id": str(utt_id), "audio": audio, "ref": row[spec["text"]], "audio_s": len(audio) / sampling_rate}
