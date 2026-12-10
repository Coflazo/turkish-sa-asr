"""Transcribe audio files with Kashgari or Bitig the way the published scores were made.

    python -m tsa.transcribe MODEL INPUT OUT.jsonl [--backend ct2|transformers] [--device cuda|cpu] [--compute TYPE]
                                                   [--long]

MODEL is a Hub id (turkish-sa-asr/kashgari-large-v1.0 or turkish-sa-asr/bitig-large-v1.0) or a local copy of one.
INPUT is a folder of audio files or a JSONL file with one {"id": ..., "audio": path} per line. OUT.jsonl gets one
{"id": ..., "text": ...} per line.

The default decoding is the one behind every published number: CTranslate2 through faster-whisper, language tr,
beam 5, no timestamp tokens, no conditioning on the previous text, float16 on a GPU. Each file is one utterance, which
suits clips up to 30 s. For longer files, --long lets voice activity detection cut the file into speech chunks and
decodes them in batches with faster-whisper's BatchedInferencePipeline.
"""

import argparse
import json
import os
import sys

AUDIO = (".wav", ".flac", ".mp3", ".ogg", ".opus", ".m4a")


def items(path):
    if os.path.isdir(path):
        names = sorted(n for n in os.listdir(path) if n.lower().endswith(AUDIO))
        return [{"id": os.path.splitext(n)[0], "audio": os.path.join(path, n)} for n in names]
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def ct2_folder(model):
    local = model if os.path.isdir(model) else __import__("huggingface_hub").snapshot_download(model)
    return os.path.join(local, "ct2")


def ct2_transcriber(model, device, compute, long):
    from faster_whisper import BatchedInferencePipeline, WhisperModel

    whisper = WhisperModel(ct2_folder(model), device=device, compute_type=compute)
    if long:
        pipe = BatchedInferencePipeline(whisper)
        run = lambda audio: pipe.transcribe(audio, language="tr", beam_size=5, without_timestamps=True)  # noqa: E731
    else:
        run = lambda audio: whisper.transcribe(  # noqa: E731
            audio,
            language="tr",
            task="transcribe",
            beam_size=5,
            without_timestamps=True,
            condition_on_previous_text=False,
        )
    return lambda audio: " ".join(s.text.strip() for s in run(audio)[0])


def hf_transcriber(model, device, long):
    import torch
    from transformers import pipeline

    dtype = torch.float16 if device == "cuda" else torch.float32
    asr = pipeline("automatic-speech-recognition", model=model, dtype=dtype, device=device)
    kwargs = {"generate_kwargs": {"language": "tr", "task": "transcribe", "num_beams": 5}}
    if long:
        kwargs["chunk_length_s"] = 30
    return lambda audio: asr(audio, **kwargs)["text"].strip()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("input")
    p.add_argument("out")
    p.add_argument("--backend", choices=["ct2", "transformers"], default="ct2")
    p.add_argument("--device", default="cuda")
    p.add_argument("--compute", default=None, help="CTranslate2 compute type (default float16 on cuda, int8 on cpu)")
    p.add_argument("--long", action="store_true", help="files longer than 30 s: VAD chunks, batched")
    a = p.parse_args()
    if a.backend == "ct2":
        compute = a.compute or ("float16" if a.device == "cuda" else "int8")
        transcribe = ct2_transcriber(a.model, a.device, compute, a.long)
    else:
        transcribe = hf_transcriber(a.model, a.device, a.long)
    todo = items(a.input)
    with open(a.out, "w", encoding="utf-8") as out:
        for n, item in enumerate(todo, 1):
            out.write(json.dumps({"id": item["id"], "text": transcribe(item["audio"])}, ensure_ascii=False) + "\n")
            print(f"{n}/{len(todo)}", end="\r", file=sys.stderr, flush=True)
    print(file=sys.stderr)


if __name__ == "__main__":
    main()
