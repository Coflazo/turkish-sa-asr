"""Decode and score test sets with CTranslate2: int8 on CPU cores, or float16 on CUDA GPUs.

    python -m tsa.eval.ct2 kashgari=turkish-sa-asr/kashgari-large-v1.0 base=openai/whisper-large-v3 \
        --sets fleurs_tr_test --out scores.json [--device cuda] [--limit N] [--shard K/N]

Models come first, because --sets takes every word after it. Each model is converted (int8 for CPU, float16 for GPU),
decoded by a process pool (CPU: one model copy per worker with 4 threads each, GPU: one worker per GPU) and scored
with tr-norm-v1. Decoding is the same on both devices: beam 5, no timestamps, no conditioning on the previous text.
This is how every hypothesis in results/hyps was made. Each result records the set's audio seconds, the wall time to
decode it with all workers and their ratio (rtf), which is throughput, not the latency of one stream.
--shard K/N keeps every Nth utterance from the Kth, so a set too long for one session can be split and pooled.
"""

import argparse
import json
import os
import shutil
from itertools import islice
from multiprocessing import get_all_start_methods, get_context

_model = None


def runtime(device, workers, n_gpus=0, compute=None):
    """Return (quantization, compute_type, workers, start method) for a device, with one worker per GPU on CUDA.
    compute overrides the default precision (int8 on CPU, float16 on CUDA)."""
    if device == "cpu":
        # fork shares the loaded test set with the workers, but Windows only has spawn.
        method = "fork" if "fork" in get_all_start_methods() else "spawn"
        return compute or "int8", compute or "int8", workers, method
    if device == "cuda":
        if n_gpus < 1:
            raise RuntimeError("--device cuda but CTranslate2 sees no GPU")
        # spawn, so each worker gets its own CUDA context.
        return compute or "float16", compute or "float16", n_gpus, "spawn"
    raise ValueError(f"unknown device {device!r}")


def _init(ct2_dir, threads, device="cpu", compute_type="int8", counter=None):
    global _model
    from faster_whisper import WhisperModel

    if device == "cuda":
        # Each worker takes the next GPU.
        with counter.get_lock():
            index, counter.value = counter.value, counter.value + 1
        _model = WhisperModel(ct2_dir, device="cuda", device_index=index, compute_type=compute_type)
    else:
        _model = WhisperModel(ct2_dir, device="cpu", compute_type=compute_type, cpu_threads=threads)


def _transcribe(item):
    segments, _ = _model.transcribe(
        item["audio"],
        language="tr",
        task="transcribe",
        beam_size=5,
        without_timestamps=True,
        condition_on_previous_text=False,
    )
    # segments is lazy, so joining it runs the decoding.
    return item["id"], " ".join(s.text.strip() for s in segments)


def convert(model, out_dir, quantization="int8"):
    from ctranslate2.converters import TransformersConverter

    TransformersConverter(model, copy_files=["tokenizer.json", "preprocessor_config.json"]).convert(
        out_dir, quantization=quantization, force=True
    )
    return out_dir


def score_models(
    models, sets, workers, threads=4, limit=None, work="/tmp/ct2", device="cpu", compute=None, shard=(0, 1)
):
    import time

    from tsa.eval.metrics import score
    from tsa.eval.testsets import load_testset

    n_gpus = 0
    if device == "cuda":
        import ctranslate2

        n_gpus = ctranslate2.get_cuda_device_count()
    quantization, compute_type, workers, method = runtime(device, workers, n_gpus, compute)
    ctx = get_context(method)
    k, n = shard
    # Load each set once and decode it with every model.
    data = {name: list(islice(load_testset(name), limit))[k::n] for name in sets}
    results, hyps_out = [], {}
    for tag, model in models.items():
        ct2_dir = convert(model, os.path.join(work, tag), quantization=quantization)
        counter = ctx.Value("i", 0)
        with ctx.Pool(workers, _init, (ct2_dir, threads, device, compute_type, counter)) as pool:
            for name, items in data.items():
                t = time.time()
                hyps = dict(pool.imap_unordered(_transcribe, items, chunksize=1))
                decode_s = time.time() - t
                audio_s = sum(it["audio_s"] for it in items)
                res = score([it["ref"] for it in items], [hyps[it["id"]] for it in items])
                results.append(
                    {
                        "model": tag,
                        "testset": name,
                        "n_utts": len(items),
                        "device": f"{device} {compute_type}",
                        "workers": workers,
                        "audio_s": round(audio_s, 1),
                        "decode_s": round(decode_s, 1),
                        "rtf": round(decode_s / audio_s, 4) if audio_s else None,
                        **{k: v for k, v in res.items() if not isinstance(v, list)},
                    }
                )
                hyps_out[f"{tag}/{name}"] = hyps
                hyps_out[f"refs/{name}"] = {it["id"]: it["ref"] for it in items}
                print(json.dumps(results[-1]), flush=True)
        # A large-v3 conversion takes 3 GB, so the disk holds one at a time.
        shutil.rmtree(ct2_dir, ignore_errors=True)
    return results, hyps_out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+", help="tag=model_dir_or_hub_id")
    parser.add_argument("--sets", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 4))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--compute", help="CTranslate2 precision, for example int8_float16 on CUDA")
    parser.add_argument("--shard", default="0/1", help="K/N: every Nth utterance from the Kth")
    args = parser.parse_args()
    models = dict(m.split("=", 1) for m in args.models)
    results, hyps = score_models(
        models,
        args.sets,
        args.workers,
        limit=args.limit,
        device=args.device,
        compute=args.compute,
        shard=tuple(int(x) for x in args.shard.split("/")),
    )
    json.dump(results, open(args.out, "w", encoding="utf-8"), indent=2)
    json.dump(hyps, open(args.out.replace(".json", "_hyps.json"), "w", encoding="utf-8"), ensure_ascii=False)


if __name__ == "__main__":
    main()
