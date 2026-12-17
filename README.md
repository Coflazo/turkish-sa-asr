# Kashgari and Bitig: open speech recognition for Turkish

<p align="center">
  <a href="https://github.com/Coflazo/turkish-sa-asr/releases/download/v1.0/kashgari-bitig-film.mp4"><img src="docs/figures/film.webp" width="720" alt="A 25 second silent film. Two open Turkish speech models, Kashgari and Bitig. On the FLEURS test set, whisper-large-v3 has a word error rate of 6.05%, Kashgari 4.53% and Bitig 4.69%. On TurkASR-Bench, Bitig is first and Kashgari fifth of 35 models, and the top five are within 0.33 points. Kashgari is for research. Bitig is Apache 2.0 and free for commercial use."></a>
</p>

On the 743 utterances of the FLEURS Turkish test set, whisper-large-v3 (Radford et al., 2023) as released by OpenAI
gets 6.05% of the words wrong. We fine-tuned it on Turkish speech into two models, Kashgari and Bitig, decoded all
three with beam 5 in float16 and scored them with our Turkish normalizer: Kashgari gets 4.53% wrong and Bitig 4.69%,
so for Kashgari that is 1.53 points fewer errors, with a 95% interval of 1.09 to 1.98. Bitig is Apache 2.0, commercial
use included, and Kashgari is for research only.

The rest of this page is the technical report on both models, with every number tied to a file in `results/` that one
command rebuilds.

[Bitig on Hugging Face](https://huggingface.co/turkish-sa-asr/bitig-large-v1.0) ·
[Kashgari on Hugging Face](https://huggingface.co/turkish-sa-asr/kashgari-large-v1.0) ·
[Paper (PDF)](paper/main.pdf) · [Protocol](docs/protocol.md) · [Every number and its source](docs/claims.md) ·
[Cite](#citation) · [DOI 10.5281/zenodo.25075447](https://doi.org/10.5281/zenodo.25075447)

Türkçe konuşma tanıma (sesten yazıya) için iki açık model. Bitig Apache 2.0 lisanslıdır ve ticari kullanım için
ücretsizdir, Kashgari yalnızca araştırma içindir.

| Model | Licence | Use | Weights |
|---|---|---|---|
| Bitig Large 1.0 | Apache 2.0 | anything, commercial products included | [turkish-sa-asr/bitig-large-v1.0](https://huggingface.co/turkish-sa-asr/bitig-large-v1.0) |
| Kashgari Large 1.0 | research evaluation licence | research only, each access request is read by hand | [turkish-sa-asr/kashgari-large-v1.0](https://huggingface.co/turkish-sa-asr/kashgari-large-v1.0) |

Neither model changes the whisper-large-v3 architecture (1.54B parameters), so both run wherever whisper-large-v3
runs and just as fast: each repo on the Hub has the Transformers weights and, in `ct2/`, a CTranslate2 copy for
faster-whisper.

## Listen

Each card plays one clip from the FLEURS Turkish test set and writes the model's words at the times the model gives
for them. The number on the right is the running word accuracy against the reference after tr-norm-v1, and its last
value is one minus the clip's WER. A rule fixed before decoding picked the clips
([`results/demo/cards.json`](results/demo/cards.json)). FLEURS Turkish has only male speakers in test and dev, so the
rule takes two voices that differ in pitch. Each model gets one word wrong: Bitig writes "Pichte" for "Fichte", and
Kashgari writes "Şiir" for "Şehir".

Bitig Large 1.0

https://github.com/user-attachments/assets/b8445fab-5c0e-416b-9304-7bd7b3077675

Kashgari Large 1.0

https://github.com/user-attachments/assets/ef18979e-8df2-4a5c-a290-53f8b0d40f76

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

## 1. Scoring Turkish

How many words did a model get wrong? For English the answer is nearly settled before the question is asked. For
Turkish it is not. Turkish builds words by adding suffixes: *evlerinizden* means "from your houses", so one wrong
suffix makes the whole word an error. The alphabet has a dotted and a dotless i (i, ı, İ, I), and lowercasing with
the default Unicode rules turns I into i instead of ı. Proper nouns take their suffixes after an apostrophe, as in
*Ankara'da* (Türk Dil Kurumu, n.d.-b). Numbers can be written as digits or as words (*15* or *on beş*), and the
spelling guide of the Türk Dil Kurumu (TDK) allows both in many places (Türk Dil Kurumu, n.d.-c).

A model can therefore write the right words in a different but valid form and still be marked wrong. Systems
normally normalize text before computing an error rate (Jurafsky & Martin, 2026, Chapter 16), but the rules written
for English (bracketed notes, filled pauses, contractions, English number words, US and UK spelling) handle neither
Turkish casing nor suffixes after an apostrophe nor Turkish number words. So before we
scored anything, we wrote a **normalizer** for Turkish: a function that maps both the reference and the model output
to one written form, so that only real differences remain. We call it tr-norm-v1 (`src/tsa/text/normalize.py`). It
applies four rules to both sides:

* It lowercases with Turkish rules, so I becomes ı and İ becomes i.
* It removes punctuation, apostrophes and circumflexes, so *kâğıt* and *kağıt* match.
* It writes every number as Turkish words, percent signs included (*%3,5* becomes *yüzde üç virgül beş*).
* It drops bracketed notes such as *(alkışlar)*.

Here is what it does to one sentence:

```
input        Kanunun 3. maddesi İstanbul'da nüfusun %3,5 arttığını yazar (alkışlar).
tr-norm-v1   kanunun üç maddesi istanbulda nüfusun yüzde üç virgül beş arttığını yazar
tr-norm-v2   kanunun üçüncü maddesi istanbulda nüfusun yüzde üç virgül beş arttığını yazar
```

Spelling and suffix errors still count. The two versions differ in one place: tr-norm-v2 reads an ordinal such as
*3. madde* as *üçüncü madde*, and reads dotted dates, the way the TDK guide writes them (Türk Dil Kurumu, n.d.-c).
Every claim below has to hold under both versions, so no result depends on how one normalizer reads numbers.

How much does normalization move a Turkish score? Doruk Dumlu measured it independently, on the scoring path of the
Open ASR Leaderboard (Srivastav et al., 2025), the public board for speech recognition that Hugging Face runs
(Dumlu, 2026a, 2026b). On the FLEURS Turkish test set, whisper-large-v3-turbo scores 7.03% WER under Whisper's basic
normalizer and 4.41% under the board's multilingual path. Six Turkish fixes on top of that path (Turkish casing, the
ordinal dot, the percent sign, circumflexes, joined apostrophes and the spoken bracket *parantez içinde*) bring it to
3.94%, and whisper-medium goes from 6.82% to 6.29%. Casing alone is worth only 0.08 points there, because the board
already removes punctuation and joins split words. Numbers matter more: without the step that writes digits as
words, turbo scores 4.98% instead of 4.41%. A gap of this size is larger than many of the differences between
systems in Section 4. This is why tr-norm-v1 was written and committed before any sealed score existed.

## 2. What we built

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/approach-dark.svg">
  <img alt="Bitig is fine-tuned from whisper-large-v3 on speech whose licences allow commercial use. Kashgari is fine-tuned on part of that speech and on public speech not cleared for commercial use. Both are scored with the tr-norm-v1 normalizer on four sealed test sets, with paired block bootstrap intervals and a protocol fixed in advance." src="docs/figures/approach-light.svg" width="760">
</picture>

**Figure 1.** How the two lines are built and scored.

Both models are whisper-large-v3 (Radford et al., 2023) fine-tuned on public Turkish speech, and they differ in which
licences their training speech carries. **Bitig** learns only from speech whose licence allows commercial use, and we
keep Kashgari, its outputs and any uncleared speech away from it, which is why Bitig can ship under Apache 2.0.
**Kashgari** learns from part of the same speech and also from public speech that is not cleared for commercial use,
such as speech under a non-commercial licence, audiobooks with no declared licence and recordings of the Turkish
parliament, and for that reason its weights are for research only.

Because the lines also differ in a few sources and in their training schedules, Kashgari minus Bitig on a test set
(Section 4 gives it for all four) measures the two lines as built and cannot be read as the effect of any one source.
All training ran on Kaggle's free notebooks, and
we do not publish the data mix, the filtering or the training settings, although the model cards list every source with
its licence.

## 3. How we scored the models

Every time a test set is scored, the result can steer the next change to the model, and after enough rounds of this
the test set works like a dev set. So we wrote the scoring rules down and committed them before any score existed: on 7 December 2026 we froze
both models, from that day each test set got exactly one scoring run per frozen model, and the table of SHA256 hashes
in `docs/protocol.md` fixes what every pre-registration file said and when it was committed.

### Word error rate

Take a reference of N words. After normalizing both sides we line the transcript up against it word by word, using
as few edits as possible, and every edit is a word the model substituted (S), deleted (D) or inserted (I). The
**word error rate** (WER) counts those edits against the length of the reference:

$$\mathrm{WER} = 100 \times \frac{S + D + I}{N}$$

Because insertions count, WER can exceed 100%. A score over a whole test set pools the errors and the reference
words of all its utterances before dividing.

Take one sentence from the FLEURS test set (clip `7863199354759930199`). The reader says *oluşur*
("is made of") twice, and whisper-large-v3 writes *oluşuyor* both times:

```
REF   evrendeki her şey maddeden oluşur   her madde atomlar denilen küçük parçacıklardan oluşur
HYP   evrendeki her şey maddeden oluşuyor her madde atomlar denilen küçük parçacıklardan oluşuyor
                                 S                                                       S
```

The stem is right and the tense suffix is wrong, twice. That is 2 substitutions in 12 words, a WER of 16.7% on this
sentence, although every stem was heard correctly. Kashgari and Bitig both write *oluşur*. Much of what separates
Turkish systems is errors of this kind: a suffix, not a word.

### Test sets

| Set | What it is | Utterances | Bootstrap block | Licence |
|---|---|---:|---|---|
| FLEURS test | read Wikipedia sentences (Conneau et al., 2023) | 743 | sentence | CC BY 4.0 |
| Common Voice 17 test | sentences read by volunteers (Ardila et al., 2020) | 2,000 | speaker | CC0 |
| Parliament | 10 whole sessions of the Turkish parliament from WorldSpeech (Asonitis et al., 2026) | 1,000 | session | CC BY NC 4.0 |
| MediaSpeech | Turkish broadcast media (Kolobov et al., 2021) | 1,000 | speaker cluster | CC BY 4.0 |

Each set is pinned to one dataset commit in `src/tsa/eval/testsets.py`. Where a set is a subset, its clips are the
first n by the SHA1 of their id, so anyone can rebuild the same subset. WorldSpeech splits clips at random, which puts
the same sessions in its train and test splits. We hold out 10 whole sessions instead, picked by the SHA1 of their
source URL, and neither model trained on them.

### Decoding

Kashgari, Bitig and whisper-large-v3 were all decoded with the same settings, in CTranslate2 (OpenNMT, n.d.) through
faster-whisper (SYSTRAN, n.d.): float16 on a GPU, language tr, beam size 5, no timestamp tokens and no conditioning on
the previous text. Each of the other open models ran in its authors' own inference code (Transformers, NeMo or the
model's own package) with the settings its card gives. We called the two APIs through their public endpoints.

### Statistics

Every comparison is the difference in WER between two systems on the same utterances, ours minus theirs, in points:

$$\Delta = \mathrm{WER}_{\text{ours}} - \mathrm{WER}_{\text{theirs}}$$

A negative Δ means fewer errors for our model. But is a difference like −1.53 real, or could the sentences that happened to be in the test set produce it? The classic test for
two speech recognizers, the matched-pair sentence segment word error test of Gillick and Cox (1989), compares error
counts segment by segment and assumes that segments are independent, which our test sets do not satisfy: FLEURS
reads most sentences two or three times, Common Voice has many clips per speaker, and parliament clips come from
long sittings, so treating those clips as independent would make every interval too narrow.

We therefore use a paired **block bootstrap**, which resamples whole groups of related clips rather than single
clips (Künsch, 1989). Each of 10,000 resamples draws blocks (a sentence, a speaker, a session or a speaker cluster)
with replacement and recomputes Δ on the same draw for both systems, following Efron and Tibshirani (1993) as Bisani
and Ney (2004) apply the bootstrap to speech recognition, and the 2.5th and 97.5th percentiles of the resampled Δ give
the 95% interval.

A comparison counts as a win only if its interval lies wholly below zero under tr-norm-v1 and under tr-norm-v2.
Otherwise it is a tie or a loss, and we call it that. Holm's correction (Holm, 1979) runs over the 52 comparisons of
each model and is reported next to the raw intervals.

## 4. Results

This section gives the scores in three steps: our four test sets, other systems on the same sets, and two boards
that other people run.

### Four test sets

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/sets-dark.svg">
  <img alt="WER on the four test sets. FLEURS: whisper-large-v3 6.05, Kashgari 4.53, Bitig 4.69. Common Voice: 7.90, 5.39, 6.09. Parliament: 9.59, 6.60, 9.48. MediaSpeech: 11.21, 11.28, 10.16." src="docs/figures/sets-light.svg" width="760">
</picture>

**Figure 2.** WER on the four sealed test sets after tr-norm-v1, for whisper-large-v3, Kashgari and Bitig. Lower
is better.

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

**Figure 3.** Difference in WER on the FLEURS Turkish test set, our model minus each other system, with 95% block
bootstrap intervals. An interval wholly left of zero is a win for our model.

We ran every system in this chart on the same 743 FLEURS utterances and scored it with the same normalizer. Both
models are ahead of every open model we measured, and of the Speechmatics batch API. Gemini 3.5 Transcribe is a tie:
Kashgari minus Gemini is 0.22 [−0.29, 0.71]. Gemini ran on the free tier, which forced joined requests of several
utterances, so that comparison resamples the 28 requests and its interval is wider.

The open models are
[nvidia/nemotron-3.5-asr-streaming-0.6b](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b),
[Qwen/Qwen3-ASR-1.7B-hf](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf),
[facebook/seamless-m4t-v2-large](https://huggingface.co/facebook/seamless-m4t-v2-large),
[hf-audio/omniasr-llm-7b-v2](https://huggingface.co/hf-audio/omniasr-llm-7b-v2),
[openai/whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo),
[erayyapagci/balbal-v2-manas](https://huggingface.co/erayyapagci/balbal-v2-manas),
[BuzzASR/turkish](https://huggingface.co/BuzzASR/turkish),
[turkmedstt/whisper-large-v3-turkish-general](https://huggingface.co/turkmedstt/whisper-large-v3-turkish-general) and the
TR community 128 and 64 streaming models of [Banafo/Kroko-ASR](https://huggingface.co/Banafo/Kroko-ASR), which we
added on 16 December, after they joined TurkASR-Bench and before we decoded them.
whisper-large-v3 appears twice: once decoded with CTranslate2 like our models, and once through Transformers.

### What the pre-registration asked, and what happened

The protocol set three claims in advance, before we had a single sealed score. None of them held, and all three are reported below.

1. **Lower WER than every open model we measured, on all four sets.** Not met. MediaSpeech is where Kashgari is weakest:
   six open models are ahead of it, and three tie with it. On Common Voice, balbal-v2-manas ties it (0.22 [−0.28, 0.73]).
2. **The same against the APIs whose terms allow benchmarking.** Not met. Gemini ties Kashgari on FLEURS, and on
   Common Voice both Speechmatics (−0.13 [−0.71, 0.44]) and Gemini (−0.50 [−1.15, 0.16]) tie it.
3. **Kashgari below 3.1% WER on FLEURS.** Not met. It scored 4.53%.

So this report makes no claim that either model is the most accurate Turkish system. What holds is narrower:
Kashgari passes 39 of its 52 comparisons and Bitig 38 of 52, after Holm's correction. The full list of wins, ties
and losses is in `results/sealed_v4.json`.

### Outside boards

Two public boards ran the models themselves, so the numbers below come from them and not from us.

| Board | What it tests | Kashgari | Bitig | Place |
|---|---|---:|---:|---|
| TurkASR-Bench (Tuncer, 2026), digits written as words | 5,200 utterances from 7 sources | 12.37 | 12.04 | Bitig 1st, Kashgari 5th of 35 |
| COSMOS Speech Benchmark (YTU COSMOS, 2026), real calls | unpublished recordings of real calls | 22.25 | 24.43 | Kashgari 8th of 19, first among open models |

On TurkASR-Bench, the top five sit within 0.33 points of each other: the board's own paired bootstrap cannot tell any
two neighbours it tested among them apart, and it has not yet tested the two Kroko models added on 11 December, so we do not read those ranks as a win. On COSMOS, Kashgari is the first open model by 0.09 points,
and the seven systems ahead of it are closed (snapshots of both boards are in `results/boards/`).

Since the board has not compared the Kroko models yet, we ran both of them on our four sealed sets ourselves, decoded as their own example does, and added them to the comparisons above. Both of our models make fewer errors than both Kroko models on FLEURS, Common Voice and parliament. On MediaSpeech, Kroko 64 is ahead of Kashgari by 1.20 points [0.40, 2.06] and ties Bitig at 0.08 [−0.55, 0.78]. Kroko 128 writes nothing for any of the 716 Common Voice clips of 2 seconds or less. We did not plan this check in advance, but on the 1,284 longer clips its WER is still 25.84 against 5.58 for Kashgari (`results/kroko_cv17_length_view.json`).

### Errors by type

Where do the gains come from? To find out, `scripts/error_analysis.py` lines each output up with its reference after
tr-norm-v1 and puts every error in exactly one class:

* **letters:** fold ç, ğ, ı, ö, ş and ü to plain letters and the two words match, so only a Turkish letter was wrong.
* **suffix:** same stem of at least 4 letters, different ending (*oluşur* against *oluşuyor*).
* **other:** every other substituted word.
* **deleted** and **inserted** words.

| Errors per 100 words, four sets pooled | letters | suffix | other | deleted | inserted | WER |
|---|---:|---:|---:|---:|---:|---:|
| whisper-large-v3 | 0.12 | 1.81 | 3.19 | 2.19 | 2.07 | 9.38 |
| Kashgari | 0.06 | 1.41 | 2.76 | 1.32 | 2.26 | 7.82 |
| Bitig | 0.11 | 1.75 | 2.78 | 1.79 | 2.03 | 8.47 |

Turkish letters are a small part of the problem for every system once the normalizer handles casing. Pooled over
the four sets, the largest difference between Kashgari and whisper-large-v3 is in dropped words (0.87 points), but
almost all of it comes from MediaSpeech, where more insertions and more wrong words cancel it. On the three sets
where Kashgari is ahead, most of its gain is fewer wrong words, fewer insertions and fewer suffix errors.

On MediaSpeech, 614 of Kashgari's 1,000 outputs are written in lowercase without any punctuation. That is how the
MediaSpeech references are written, but neither whisper-large-v3 nor Bitig writes this way there. Many of these
outputs also split suffixes off the word, as in *türkiye nin* and *i stanbul*, and no reference in the four sets
does that. Split words explain 3.04 of Kashgari's 11.28 points on MediaSpeech, against 0.88 for whisper-large-v3
and 0.86 for Bitig. We
think broadcast audio pulls Kashgari toward the transcript style of part of its research data. It is the main reason
Kashgari does not beat whisper-large-v3 on that set, and the first thing to fix in a next version.

### Speed and memory

Neither model changes the architecture, so running either costs the same as running whisper-large-v3, and we report
speed as the **real-time factor** (RTF), the decoding time divided by the audio duration (lower is faster).

| Setting | Measured | RTF |
|---|---|---:|
| Kaggle, 2 x T4, CTranslate2 float16, beam 5 | whisper-large-v3 on 338 FLEURS dev clips | 0.045 |
| Laptop RTX 4050 (6 GB), int8_float16, with voice activity detection | Kashgari on 40 FLEURS dev clips | 0.081 |
| Same laptop and settings | whisper-large-v3 on the same clips | 0.081 |

In CTranslate2 the float16 weights take 3.09 GB, and int8_float16 fits on the 6 GB RTX 4050 laptop GPU in the table.
On an earlier fine-tune of the same architecture int8_float16 cost 0.29 [−0.06, 0.73] WER points against float16
(within noise), but every claim in this report uses float16, and on a CPU both models pass an int8 smoke test on 20
FLEURS clips (`results/speed.json`).

## 5. Limitations

* Broadcast speech is the hardest of our four sets: on MediaSpeech Kashgari only ties whisper-large-v3 (for the
  split-suffix reason in Section 4), and Bitig, which does better there, still gets 10.16% of the words wrong, more
  than twice its 4.69% on FLEURS.
* The parliament set favours Kashgari, whose research data has Turkish parliament speech from other sessions (the 10
  test sessions are held out), so that set is in domain for Kashgari and out of domain for Bitig.
* We have no telephone audio in the sealed sets, and on COSMOS, which is real calls, Kashgari scores 22.25 and Bitig
  24.43.
* A few test clips might be in the training audio: an audio fingerprint check found 1 of the 1,000 MediaSpeech test
  clips in Kashgari's training audio and 4 in Bitig's, and without them the scores move by 0.01 and 0.02 points, but
  that check finds only about 6 in 10 degraded copies, so some may slip past it.
* Nemotron-3.5-Transcribe-30B-A4B is not in the comparison, and the APIs (Gemini 3.5 Transcribe and the Speechmatics
  batch API) were not run on parliament or MediaSpeech.
* The TDK guide allows *ile* ("with") to stand apart or to join the word before it (Türk Dil Kurumu, n.d.-a), but
  tr-norm-v1 does not join it: on one FLEURS sentence whisper-large-v3 writes *tüfeği ile* for the reference
  *tüfeğiyle* and is charged two errors for a correct transcript. The next normalizer version should join *ile*, but
  we left tr-norm-v1 alone once the first scores were in.
* Scores depend on the normalizer: every claim here holds under both tr-norm-v1 and tr-norm-v2, a third version could
  still move a number, and the two boards in Section 4 use rules of their own, which is part of why their numbers
  differ from ours.
* Nothing was tuned on the test sets, each of which we scored once per frozen model, and the numbers therefore describe
  one version of each model and no other.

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

`docs/claims.md` lists every number on this page next to the file it comes from, and the commands below rebuild them all:

```bash
pip install -e ".[eval,dev]"
python scripts/fetch_refs.py                  # references from the pinned dataset commits, into refs/
python scripts/cv17_speakers.py speakers.json validated.tsv other.tsv invalidated.tsv   # your Common Voice 17 tr copy
python scripts/score_sealed.py --refs refs --speakers speakers.json --check
python scripts/error_analysis.py
python scripts/figures.py --check
pytest
```

`score_sealed.py --check` recomputes every WER and every interval (each model against whisper-large-v3, and Kashgari
against Bitig) and exits with an error if any number differs from `results/sealed_v4.json`. Decoding the test sets
again takes `python -m tsa.transcribe` on each of them.

## 8. Summary

This report has introduced two open speech recognition models for Turkish and the protocol we used to score them.
The main points:

* Turkish needs its own normalizer before WER means anything. Ours writes numbers as words and handles Turkish
  casing, apostrophes and circumflexes, and every claim holds under two versions of it.
* Kashgari gets 4.53% WER on FLEURS, 1.53 points [1.09, 1.98] fewer errors than whisper-large-v3. It is also ahead
  on Common Voice and parliament, and ties on broadcast media.
* Bitig, the Apache 2.0 model, is ahead of whisper-large-v3 on FLEURS, Common Voice and broadcast media, and ties on
  parliament.
* None of the three pre-registered claims was met, so we claim no first place. Kashgari passes 39 and Bitig 38 of 52 comparisons after Holm's correction.
* Where Kashgari is ahead, most of its gain is fewer wrong words, fewer insertions and fewer suffix errors. Its main
  weakness is split suffixes on broadcast audio.

## 9. Status as of 10 December 2026

On 8 November 2026 we opened [issue #279](https://github.com/huggingface/open_asr_leaderboard/issues/279)
asking the Open ASR Leaderboard (Srivastav et al., 2025) to add Turkish, which it does not list yet, and on 20 November
Eric Bezzam of Hugging Face (one of the authors of the board's paper) welcomed the addition. Doruk Dumlu works with us
on this: his measurements of how the board scores Turkish (Section 1) led to the fixes we proposed in
[pull request #317](https://github.com/huggingface/open_asr_leaderboard/pull/317) on 3 December, and on 4 December he
reran the scoring, found one bug in the ordinal rule and checked the fix.
[Pull request #322](https://github.com/huggingface/open_asr_leaderboard/pull/322), opened on 7 December, adds the
Turkish FLEURS test set to the board's multilingual benchmark, and it is still open, as is #317.

## Citation

```bibtex
@techreport{oflazoglu2026kashgari,
  title       = {Kashgari and Bitig: Open Speech Recognition for {T}urkish},
  author      = {Oflazo{\u{g}}lu, {\c{C}}a{\u{g}}an},
  year        = {2026},
  institution = {GitHub},
  doi         = {10.5281/zenodo.25075447},
  url         = {https://github.com/Coflazo/turkish-sa-asr}
}
```

## Acknowledgements

Kaggle's free GPU and TPU notebooks carried all training and evaluation. Thanks to Doruk Dumlu for measuring how the
Open ASR Leaderboard scores Turkish and for reviewing the normalizer fixes, and to Eric Bezzam for welcoming Turkish
on the board. Thanks to the people behind FLEURS, Common Voice, WorldSpeech, MediaSpeech and the ISSAI Turkish Speech
Corpus for sharing their data, to the maintainers of TurkASR-Bench and the COSMOS benchmark for running the models,
and to OpenAI for releasing Whisper.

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

Dumlu, D. (2026a, November 28). *Add Turkish (tr) to the multilingual benchmark* [Comment on GitHub issue #279].
GitHub. https://github.com/huggingface/open_asr_leaderboard/issues/279#issuecomment-7240232281

Dumlu, D. (2026b). *Turkish FLEURS under the Open ASR Leaderboard scoring* [Computer software]. GitHub Gist.
https://gist.github.com/dorukdumlu/2b5be5c55c54a4118d5f781ece5eaa6d

Efron, B., & Tibshirani, R. J. (1993). *An introduction to the bootstrap*. Chapman & Hall.

Gillick, L., & Cox, S. J. (1989). Some statistical issues in the comparison of speech recognition algorithms. In
*International Conference on Acoustics, Speech, and Signal Processing* (pp. 532-535). IEEE.
https://doi.org/10.1109/ICASSP.1989.266481

Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics,
6*(2), 65-70.

Jurafsky, D., & Martin, J. H. (2026). *Speech and language processing: An introduction to natural language
processing, computational linguistics, and speech recognition with language models* (3rd ed., draft of August 19,
2026). https://web.stanford.edu/~jurafsky/slp3/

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

Srivastav, V., Zheng, S., Bezzam, E., Le Bihan, E., Koluguri, N. R., Żelasko, P., Majumdar, S., Moumen, A., &
Gandhi, S. (2025). *Open ASR Leaderboard: Towards reproducible and transparent multilingual and long-form speech
recognition evaluation* (arXiv:2510.06961). arXiv. https://arxiv.org/abs/2510.06961

SYSTRAN. (n.d.). *faster-whisper* [Computer software]. GitHub. Retrieved December 10, 2026, from
https://github.com/SYSTRAN/faster-whisper

Tuncer, N. Y. (2026). *Turkish ASR leaderboard* [Leaderboard]. Hugging Face. Retrieved December 10, 2026, from
https://huggingface.co/spaces/yagmurtuncer/turkish-asr-leaderboard

Türk Dil Kurumu. (n.d.-a). *İle'nin yazılışı*. Retrieved December 10, 2026, from
https://tdk.gov.tr/icerik/yazim-kurallari/ilenin-yazilisi/

Türk Dil Kurumu. (n.d.-b). *Kesme işareti*. Retrieved December 10, 2026, from
https://tdk.gov.tr/icerik/yazim-kurallari/kesme-isareti/

Türk Dil Kurumu. (n.d.-c). *Sayıların yazılışı*. Retrieved December 10, 2026, from
https://tdk.gov.tr/icerik/yazim-kurallari/sayilarin-yazilisi/

YTU COSMOS. (2026). *COSMOS speech benchmark* [Leaderboard]. Hugging Face. Retrieved December 10, 2026, from
https://huggingface.co/spaces/ytu-ce-cosmos/Turkish-Speech-Benchmark
