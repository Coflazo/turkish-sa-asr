# Kashgari and Bitig: open speech recognition for Turkish

Kashgari and Bitig are two Turkish speech to text models, fine tuned from whisper-large-v3. On the FLEURS Turkish
test set, Kashgari gets 4.53% of words wrong and Bitig 4.69%, against 6.05% for whisper-large-v3 decoded the same
way. For Kashgari that is 1.53 points fewer errors, with a 95% interval of 1.09 to 1.98. Bitig is Apache 2.0 and free
for commercial use. Kashgari is shared for research only.

This page is the technical report behind both models. Every number in it points to a file in this repo, and one
command rebuilds them.

[Bitig on Hugging Face](https://huggingface.co/turkish-sa-asr/bitig-large-v1.0) ·
[Kashgari on Hugging Face](https://huggingface.co/turkish-sa-asr/kashgari-large-v1.0) ·
[Protocol](docs/protocol.md) · [Every number and its source](docs/claims.md) · [Cite](#citation)

Türkçe konuşma tanıma (sesten yazıya) için iki açık model. Bitig Apache 2.0 lisanslıdır ve ticari kullanım için
ücretsizdir, Kashgari yalnızca araştırma içindir.

| Model | Licence | Use | Weights |
|---|---|---|---|
| Bitig Large 1.0 | Apache 2.0 | anything, commercial products included | [turkish-sa-asr/bitig-large-v1.0](https://huggingface.co/turkish-sa-asr/bitig-large-v1.0) |
| Kashgari Large 1.0 | research evaluation licence | research only, each access request is read by hand | [turkish-sa-asr/kashgari-large-v1.0](https://huggingface.co/turkish-sa-asr/kashgari-large-v1.0) |

Both keep the whisper-large-v3 architecture (1.54B parameters), so they run anywhere whisper-large-v3 runs and at the
same speed. Each Hub repo holds Transformers weights and a CTranslate2 copy in `ct2/` for faster-whisper.

## Quick start

With faster-whisper (`pip install faster-whisper "av<19"`), which is how every score below was made:

```python
from faster_whisper import WhisperModel
from huggingface_hub import snapshot_download

path = snapshot_download("turkish-sa-asr/bitig-large-v1.0", allow_patterns=["ct2/*"])
# on a CPU: device="cpu", compute_type="int8"
model = WhisperModel(f"{path}/ct2", device="cuda", compute_type="float16")
segments, _ = model.transcribe("audio.wav", language="tr", beam_size=5, condition_on_previous_text=False)
print(" ".join(s.text.strip() for s in segments))
```

With Transformers:

```python
from transformers import pipeline

asr = pipeline("automatic-speech-recognition", model="turkish-sa-asr/bitig-large-v1.0")
print(asr("audio.wav", generate_kwargs={"language": "turkish", "num_beams": 5})["text"])
```

For Kashgari, request access on its model page, log in with `hf auth login`, and use
`turkish-sa-asr/kashgari-large-v1.0` instead. To transcribe a folder with exactly the published settings:

```bash
git clone https://github.com/Coflazo/turkish-sa-asr && cd turkish-sa-asr
pip install -e ".[transcribe]"
python -m tsa.transcribe turkish-sa-asr/bitig-large-v1.0 my_audio/ out.jsonl   # add --long for files over 30 s
```

## 1. Why Turkish needs its own scoring

Turkish builds words by adding suffixes. "Evlerinizden" means "from your houses", and one wrong suffix makes the
whole word an error. The alphabet has a dotted and a dotless i (i, ı, İ, I), and lowercasing with the default Unicode
rules turns "I" into "i" instead of "ı". Proper nouns take their suffixes after an apostrophe, as in "Ankara'da"
(Türk Dil Kurumu, n.d.-b). Numbers can be written as digits or as words ("15" or "on beş"), and the spelling guide of
the Türk Dil Kurumu (TDK) allows both in many places (Türk Dil Kurumu, n.d.-a).

So a model can write the right words in a different but valid form and still be marked wrong. A plain step that
lowercases and strips punctuation does not fix that for Turkish. Before scoring anything, I wrote a normalizer for
it, tr-norm-v1 (`src/tsa/text/normalize.py`). It runs on the reference and on the output alike:

* It lowercases with Turkish rules, so I becomes ı and İ becomes i.
* It removes punctuation, apostrophes and circumflexes, so "kâğıt" and "kağıt" match.
* It writes every number as Turkish words, percent signs included ("%3,5" becomes "yüzde üç virgül beş").
* It drops bracketed notes such as "(alkışlar)".

Spelling and suffix errors still count. A second version, tr-norm-v2, reads ordinals ("3. madde" is "üçüncü madde")
and dotted dates the way the TDK guide writes them (Türk Dil Kurumu, n.d.-a). Every claim below has to hold under
both versions, so no result depends on how one normalizer reads numbers.

## 2. What was built

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/approach-dark.svg">
  <img alt="Bitig is fine tuned from whisper-large-v3 on speech whose licences allow commercial use. Kashgari is fine tuned on that speech and on speech licensed for research only. Both are scored with the tr-norm-v1 normalizer on four sealed test sets, with paired block bootstrap intervals and a protocol fixed in advance." src="docs/figures/approach-light.svg" width="760">
</picture>

Both models start from whisper-large-v3 (Radford et al., 2023) and are fine tuned on Turkish speech. The two lines
differ only in what data they may learn from.

* **Bitig** learns only from speech whose licence allows commercial use. It never sees Kashgari, its outputs or the
  research data, which is what lets it ship under Apache 2.0.
* **Kashgari** learns from the same speech plus speech that is licensed for research only, Turkish parliament
  recordings included. That makes it more accurate on read speech and parliament, and it is why its weights are for
  research only.

All training ran on Kaggle's free notebooks. The data mix, filtering and training settings are not part of this
release. The model cards list the public training sets.

## 3. How the models were scored

The rules were written down and committed before the scores existed. Both models were frozen on 7 December 2026,
and each test set was scored once per frozen model. `docs/protocol.md` has the full protocol, and its table of SHA256
hashes fixes the content of every pre registration file together with its commit time.

### Test sets

| Set | What it is | Utterances | Bootstrap block | Licence |
|---|---|---:|---|---|
| FLEURS test | read Wikipedia sentences (Conneau et al., 2023) | 743 | sentence | CC BY 4.0 |
| Common Voice 17 test | sentences read by volunteers (Ardila et al., 2020) | 2,000 | speaker | CC0 |
| Parliament | 10 whole sessions of the Turkish parliament from WorldSpeech (Asonitis et al., 2026) | 1,000 | session | CC BY NC 4.0 |
| MediaSpeech | Turkish broadcast media (Kolobov et al., 2021) | 1,000 | speaker cluster | CC BY 4.0 |

Each set is pinned to one dataset commit in `src/tsa/eval/testsets.py`. Where a set is a subset, its clips are the
first n by the SHA1 of their id, so anyone can rebuild the same subset. WorldSpeech splits clips at random, which
puts the same sessions in its train and test splits. I hold out 10 whole sessions instead, picked by the SHA1 of
their source URL, and neither model trained on them.

### Decoding

Kashgari, Bitig and whisper-large-v3 were decoded the same way: CTranslate2 (OpenNMT, n.d.) through faster-whisper
(SYSTRAN, n.d.), float16 on a GPU, language tr, beam 5, no timestamp tokens and no conditioning on the previous text.
The other open models in the comparison ran through their authors' own inference code (Transformers, NeMo or the
model's own package), decoded the way their cards describe. The two APIs ran through their public endpoints.

### Statistics

Every comparison is the difference in WER, ours minus theirs, in points, over the same utterances. Its 95% interval
comes from a paired bootstrap with 10,000 resamples, the method of Efron and Tibshirani (1993) as Bisani and Ney
(2004) apply it to speech recognition. The bootstrap resamples whole blocks rather than single clips (Künsch, 1989),
because FLEURS reads most sentences two or three times, Common Voice has many clips per speaker and parliament clips
come from long sittings. Treating those clips as independent would make the intervals too narrow.

A comparison counts as a win only if its interval lies wholly below zero under tr-norm-v1 and under tr-norm-v2.
Otherwise it is a tie or a loss, and I call it that. Holm's correction (Holm, 1979) runs over the 44 comparisons of
each model and is reported next to the raw intervals.

## 4. Results

### Four test sets

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/sets-dark.svg">
  <img alt="WER on the four test sets. FLEURS: whisper-large-v3 6.05, Kashgari 4.53, Bitig 4.69. Common Voice: 7.90, 5.39, 6.09. Parliament: 9.59, 6.60, 9.48. MediaSpeech: 11.21, 11.28, 10.16." src="docs/figures/sets-light.svg" width="760">
</picture>

| Set | whisper-large-v3 | Kashgari | Bitig | Kashgari minus whisper | Bitig minus whisper |
|---|---:|---:|---:|---|---|
| FLEURS | 6.05 | **4.53** | 4.69 | −1.53 [−1.98, −1.09] | −1.37 [−1.85, −0.91] |
| Common Voice 17 | 7.90 | **5.39** | 6.09 | −2.51 [−3.10, −1.96] | −1.81 [−2.35, −1.30] |
| Parliament | 9.59 | **6.60** | 9.48 | −2.99 [−3.31, −2.61] | −0.12 [−0.42, 0.11], tie |
| MediaSpeech | 11.21 | 11.28 | **10.16** | 0.07 [−0.87, 1.01], tie | −1.05 [−1.63, −0.43] |

WER is in percent after tr-norm-v1. Brackets hold the 95% block bootstrap interval of the difference in points.

Kashgari is clearly ahead of whisper-large-v3 on read speech and parliament. Bitig is ahead on read speech and on
broadcast media, and level on parliament, which it never trained on. Between the two, Kashgari leads on Common Voice
(−0.70 [−1.09, −0.32]) and parliament (−2.88 [−3.17, −2.55]), Bitig leads on MediaSpeech by 1.12 points [0.27,
1.99], and FLEURS is a tie (−0.16 [−0.48, 0.17]).

### FLEURS against other systems

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/fleurs-dark.svg">
  <img alt="WER difference on FLEURS Turkish test, ours minus each other system, with 95% intervals. Both models are ahead of every open model measured and of the Speechmatics batch API. Gemini 3.5 Transcribe is a tie." src="docs/figures/fleurs-light.svg" width="760">
</picture>

I ran every system in this chart on the same 743 FLEURS utterances and scored it with the same normalizer. Both
models are ahead of every open model I measured, and of the Speechmatics batch API. Gemini 3.5 Transcribe is a tie:
Kashgari minus Gemini is 0.22 [−0.29, 0.71]. Gemini ran on the free tier, which forced joined requests of several
utterances, so that comparison resamples the 28 requests and its interval is wider.

The open models are
[nvidia/nemotron-3.5-asr-streaming-0.6b](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b),
[Qwen/Qwen3-ASR-1.7B-hf](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf),
[facebook/seamless-m4t-v2-large](https://huggingface.co/facebook/seamless-m4t-v2-large),
[hf-audio/omniasr-llm-7b-v2](https://huggingface.co/hf-audio/omniasr-llm-7b-v2),
[openai/whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo),
[erayyapagci/balbal-v2-manas](https://huggingface.co/erayyapagci/balbal-v2-manas),
[BuzzASR/turkish](https://huggingface.co/BuzzASR/turkish) and
[turkmedstt/whisper-large-v3-turkish-general](https://huggingface.co/turkmedstt/whisper-large-v3-turkish-general).
whisper-large-v3 appears twice: once decoded with CTranslate2 like our models, and once through Transformers.

### What the pre registration asked, and what happened

The protocol named three claims before any sealed score existed. None of them was met, and I report all three.

1. **Lower WER than every open model I measured, on all four sets.** Not met. On MediaSpeech, Kashgari is behind
   five open models and ties three. On Common Voice, balbal-v2-manas ties it (0.22 [−0.28, 0.73]).
2. **The same against the APIs whose terms allow benchmarking.** Not met. Gemini ties Kashgari on FLEURS, and on
   Common Voice both Speechmatics (−0.13 [−0.71, 0.44]) and Gemini (−0.50 [−1.15, 0.16]) tie it.
3. **Kashgari below 3.1% WER on FLEURS.** Not met. It scored 4.53%.

So this report makes no claim that either model is the most accurate Turkish system. What holds is narrower:
Kashgari passes 32 of its 44 comparisons and Bitig 31 of 44, after Holm's correction. The full list of wins, ties
and losses is in `results/sealed_v4.json`.

### Outside boards

Two public boards ran the models themselves. These are their numbers, not mine.

| Board | What it tests | Kashgari | Bitig | Place |
|---|---|---:|---:|---|
| TurkASR-Bench (Tuncer, 2026), digits written as words | 5,200 utterances from 7 sources | 12.37 | 12.04 | Bitig 1st, Kashgari 3rd of 33 |
| COSMOS Speech Benchmark (YTU COSMOS, 2026), real calls | unpublished recordings of real calls | 22.25 | 24.43 | Kashgari 8th of 19, first among open models |

On TurkASR-Bench the top four are within 0.35 points, and the board's own paired bootstrap does not separate any two
neighbours among them, so the ranks there are not a win. On COSMOS, Kashgari is the first open model by 0.09 points,
and the seven systems ahead of it are closed. Snapshots of both boards are in `results/boards/`.

### Errors by type

To see where the gains come from, `scripts/error_analysis.py` aligns each output with its reference after
tr-norm-v1 and sorts every error into one class:

* **letters:** the words match once ç, ğ, ı, ö, ş and ü are folded to plain letters, so the error is a Turkish letter.
* **suffix:** the words share a stem of at least 4 letters and differ in the ending.
* **other:** any other substituted word.
* **deleted** and **inserted** words.

| Errors per 100 words, four sets pooled | letters | suffix | other | deleted | inserted | WER |
|---|---:|---:|---:|---:|---:|---:|
| whisper-large-v3 | 0.12 | 1.81 | 3.19 | 2.19 | 2.07 | 9.38 |
| Kashgari | 0.06 | 1.41 | 2.76 | 1.32 | 2.26 | 7.82 |
| Bitig | 0.11 | 1.75 | 2.78 | 1.79 | 2.03 | 8.47 |

Turkish letters are a small part of the problem for every system once the normalizer handles casing. Most of
Kashgari's gain over whisper-large-v3 is fewer dropped words (0.87 points), then fewer suffix errors and fewer wrong
words (about 0.4 points each).

The one place Kashgari makes more errors is insertions, and that comes from MediaSpeech. There, 614 of its 1,000
outputs are written in lowercase without any punctuation, with suffixes split off the word: "türkiye nin", "i
stanbul". None of the test sets is written that way, and neither whisper-large-v3 nor Bitig does it. Split words
explain 3.04 of Kashgari's 11.28 points on MediaSpeech, against 0.88 for whisper-large-v3 and 0.86 for Bitig. I think
broadcast audio pulls Kashgari toward the transcript style of part of its research data. It is the main reason
Kashgari does not beat whisper-large-v3 on that set, and the first thing to fix in a next version.

### Speed and memory

Both models have the whisper-large-v3 architecture, so they cost the same to run.

| Setting | Measured | Real time factor |
|---|---|---:|
| Kaggle, 2 x T4, CTranslate2 float16, beam 5 | whisper-large-v3 on 338 FLEURS dev clips | 0.045 |
| Laptop RTX 4050 (6 GB), int8_float16, with voice activity detection | Kashgari on 40 FLEURS dev clips | 0.081 |
| Same laptop and settings | whisper-large-v3 on the same clips | 0.081 |

The CTranslate2 float16 weights take 3.09 GB, and int8_float16 fits a 6 GB laptop GPU. On an earlier fine tune of the
same architecture, int8_float16 cost 0.29 [−0.06, 0.73] WER points against float16, which is within noise, but every
claim here uses float16. On CPU, both models pass a smoke test in int8 on 20 FLEURS clips. The details are in
`results/speed.json`.

## 5. Limitations

* Broadcast media is the weak spot. Kashgari ties whisper-large-v3 on MediaSpeech, for the reason shown above.
  Bitig is better there, but 10.16% is still more than twice its FLEURS error rate.
* Parliament favours Kashgari. Its research data includes Turkish parliament speech from other sessions, so the
  parliament test set is in domain for Kashgari and not for Bitig.
* No sealed set covers telephone audio. The COSMOS real call scores (22.25 and 24.43) show how much harder it is.
* Some test audio may also be in the training audio. An audio fingerprint check found 1 of the 1,000 MediaSpeech
  test clips in Kashgari's training audio and 4 in Bitig's. Without them the scores change by 0.01 and 0.02 points.
  The check finds about 6 in 10 degraded copies, so it can miss some.
* Not every rival is measured. Nemotron-3.5-Transcribe-30B-A4B is not in the comparison, and the APIs were not run
  on parliament or MediaSpeech.
* Scores depend on the normalizer. Holding every claim under two normalizer versions limits this but does not
  remove it. Other boards use other rules, which is part of why their numbers differ from mine.
* Each test set was scored once per model, so no tuning touched the test sets, but the numbers describe exactly one
  version of each model.

## 6. Data, licences and responsible use

The code in this repo is MIT. Bitig's weights are Apache 2.0, and Kashgari's weights are under a research evaluation
licence that rules out commercial use, redistribution and training on its outputs.

`results/hyps/` holds the outputs of Kashgari, Bitig and whisper-large-v3 for every test utterance, keyed by clip id.
It holds no reference text and no audio. `scripts/fetch_refs.py` downloads the references from each source at the
pinned commit, so the data stays with its owners and under their terms. The parliament outputs come from WorldSpeech
audio, which is CC BY NC 4.0, so they are shared for checking these results and not for commercial use. For Common
Voice, `scripts/cv17_speakers.py` rebuilds the speaker blocks from your own copy of the release, and no speaker index
is shipped.

Speech recognition makes mistakes, and it makes more of them on names, numbers and noisy audio. Do not use either
model as the only record in medical, legal or other high stakes settings without a person checking the transcript.
Do not use them to transcribe people who have not agreed to it.

## 7. Reproduce

Every number on this page is listed in `docs/claims.md` with its file. To rebuild them:

```bash
pip install -e ".[eval,dev]"
python scripts/fetch_refs.py                  # references from the pinned dataset commits, into refs/
python scripts/cv17_speakers.py speakers.json validated.tsv other.tsv invalidated.tsv   # your Common Voice 17 tr copy
python scripts/score_sealed.py --refs refs --speakers speakers.json --check
python scripts/error_analysis.py
python scripts/figures.py --check
pytest
```

`score_sealed.py --check` recomputes every WER and interval against whisper-large-v3, and Kashgari against Bitig,
then exits with an error if any number differs from `results/sealed_v4.json`. To decode from scratch instead of
using the stored outputs, run `python -m tsa.transcribe` on each test set.

## Citation

```bibtex
@techreport{oflazoglu2026kashgari,
  title       = {Kashgari and Bitig: Open Speech Recognition for {T}urkish},
  author      = {Oflazo{\u{g}}lu, {\c{C}}a{\u{g}}an},
  year        = {2026},
  institution = {GitHub},
  url         = {https://github.com/Coflazo/turkish-sa-asr}
}
```

## Acknowledgements

Kaggle's free GPU and TPU notebooks carried all training and evaluation. Thanks to the people behind FLEURS, Common
Voice, WorldSpeech, MediaSpeech and the ISSAI Turkish Speech Corpus for sharing their data, to the maintainers of
TurkASR-Bench and the COSMOS benchmark for running the models, and to OpenAI for releasing Whisper.

## References

Ardila, R., Branson, M., Davis, K., Kohler, M., Meyer, J., Henretty, M., Morais, R., Saunders, L., Tyers, F., &
Weber, G. (2020). Common Voice: A massively-multilingual speech corpus. In *Proceedings of the Twelfth Language
Resources and Evaluation Conference* (pp. 4218-4222). European Language Resources Association.
https://aclanthology.org/2020.lrec-1.520

Asonitis, A., Lanzendörfer, L. A., Berdoz, F., & Wattenhofer, R. (2026). *WorldSpeech: A multilingual speech corpus
from around the world* (arXiv:2605.09167). arXiv. https://arxiv.org/abs/2605.09167

Bisani, M., & Ney, H. (2004). Bootstrap estimates for confidence intervals in ASR performance evaluation. In *2004
IEEE International Conference on Acoustics, Speech, and Signal Processing* (Vol. 1, pp. 409-412). IEEE.
https://doi.org/10.1109/ICASSP.2004.1326009

Conneau, A., Ma, M., Khanuja, S., Zhang, Y., Axelrod, V., Dalmia, S., Riesa, J., Rivera, C., & Bapna, A. (2023).
FLEURS: Few-shot learning evaluation of universal representations of speech. In *2022 IEEE Spoken Language
Technology Workshop* (pp. 798-805). IEEE. https://doi.org/10.1109/SLT54892.2023.10023141

Efron, B., & Tibshirani, R. J. (1993). *An introduction to the bootstrap*. Chapman & Hall.

Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics,
6*(2), 65-70.

Kolobov, R., Okhapkina, O., Omelchishina, O., Platunov, A., Bedyakin, R., Moshkin, V., Menshikov, D., &
Mikhaylovskiy, N. (2021). *MediaSpeech: Multilanguage ASR benchmark and dataset* (arXiv:2103.16193). arXiv.
https://arxiv.org/abs/2103.16193

Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. *The Annals of
Statistics, 17*(3), 1217-1241. https://doi.org/10.1214/aos/1176347265

OpenNMT. (n.d.). *CTranslate2* [Computer software]. GitHub. Retrieved December 10, 2026, from
https://github.com/OpenNMT/CTranslate2

Radford, A., Kim, J. W., Xu, T., Brockman, G., McLeavey, C., & Sutskever, I. (2023). Robust speech recognition via
large-scale weak supervision. In *Proceedings of the 40th International Conference on Machine Learning* (pp.
28492-28518). PMLR. https://proceedings.mlr.press/v202/radford23a.html

SYSTRAN. (n.d.). *faster-whisper* [Computer software]. GitHub. Retrieved December 10, 2026, from
https://github.com/SYSTRAN/faster-whisper

Tuncer, N. Y. (2026). *Turkish ASR leaderboard* [Leaderboard]. Hugging Face. Retrieved December 10, 2026, from
https://huggingface.co/spaces/yagmurtuncer/turkish-asr-leaderboard

Türk Dil Kurumu. (n.d.-a). *Sayıların yazılışı*. Retrieved December 10, 2026, from
https://tdk.gov.tr/icerik/yazim-kurallari/sayilarin-yazilisi/

Türk Dil Kurumu. (n.d.-b). *Kesme işareti*. Retrieved December 10, 2026, from
https://tdk.gov.tr/icerik/yazim-kurallari/kesme-isareti/

YTU COSMOS. (2026). *COSMOS speech benchmark* [Leaderboard]. Hugging Face. Retrieved December 10, 2026, from
https://huggingface.co/spaces/ytu-ce-cosmos/Turkish-Speech-Benchmark
