# Evaluation protocol

The rules below govern every number in the report. I committed each of them before any score it governs existed (see
the SHA256 table at the end for what each file said and when), and under them each test set gets one scoring run per
frozen model.

## Test sets

| Set | Source | Utterances | Bootstrap block |
|---|---|---|---|
| FLEURS test | google/fleurs, tr_tr test split | 743 | sentence |
| Common Voice test | Common Voice 17.0 tr test, via ysdede/commonvoice_17_tr_fixed | 2,000 | speaker |
| Parliament | disco-eth/WorldSpeech tr, 10 held out sessions | 1,000 | session |
| MediaSpeech | ymoslem/MediaSpeech tr | 1,000 | speaker cluster |

Each set is pinned to one dataset commit in `src/tsa/eval/testsets.py`. Where a set is a subset, the clips are the
first n by SHA1 of their id, so the subset does not depend on row order. WorldSpeech splits clips at random, which
puts the same sessions in its train and test splits, so I rank sessions by SHA1 of their source URL and hold out the
first 10 whole sessions instead. None of these sets was used for training, tuning or picking a checkpoint.

## Decoding and text normalization

For every claim, all systems in the comparison are decoded with CTranslate2 through faster-whisper in float16 on a GPU
(never int8), with language tr, beam 5, no timestamp tokens and no conditioning on the previous text. Scores then use
tr-norm-v1 (`src/tsa/text/normalize.py`) on both references and hypotheses, so casing, punctuation, numbers written as
digits or words, circumflexes and apostrophe style do not count as errors, and a claim must also hold under tr-norm-v2,
which reads ordinal periods and dotted dates the way the TDK spelling guide writes them (*3. madde* as *üçüncü madde*).

## Statistics

* The difference is WER(ours) minus WER(theirs) in points, over the utterances both systems hold. Its 95% interval
  comes from a paired bootstrap over whole blocks (the last column of the table above), with 10,000 resamples and seed
  0, recomputed with 100,000 when the two sided p lies between 0.025 and 0.10.
* FLEURS reads most sentences two or three times, Common Voice has many clips per speaker and parliament clips come
  from long sittings, so treating clips as independent would make the intervals too narrow (the interval over single
  utterances is reported next to the block interval and decides nothing).
* To pass, a comparison needs its block interval wholly below zero under tr-norm-v1 and again under tr-norm-v2, and
  Holm's correction (52 comparisons per model, with p the larger of its two normalizers' p values) is reported beside
  the raw intervals.
* Gemini was run on requests that join several utterances, so its comparisons use the same joined requests, and the
  request is the block.

## What was pre registered and what came of it

| File | Committed (Amsterdam) | SHA256 |
|---|---|---|
| Protocol v4 | 13 Nov 2026, 03:06 | `d3854fa1c925e523578b8f64b0fb527e49d7bf661be688fe8cfbbe6227c20563` |
| Kashgari freeze | 7 Dec 2026, 11:58 | `7d3f0a14f744d783c88a84e4c660fe12a3435eee2640ab4dccaba7faade71c89` |
| Bitig freeze | 7 Dec 2026, 22:07 | `cca8f077e2baea1e5b7ed5e5fb76f1d1b91e4821cb475b033518e45bd2cf14ef` |
| Scoring rules | 8 Dec 2026, 00:52 | `ab5add9dac31864ea67dafd440c6d99b293bf2d5533af2fa6a51b732d90df8bc` |
| Kroko rivals | 16 Dec 2026, 18:46 | `9f0471bb956a21902ba95a6102bbecc1db4fbc6c52b90b4105be460ce38da07d` |

The files themselves stay private because they name training details, but the hashes fix their content, so anyone
can check them if they are ever released.

The protocol set three claims in advance, and I report all three:

1. Lower WER than every open model I measured, on all four sets. Not met: on MediaSpeech Kashgari is behind six open models and ties three, and on Common Voice balbal-v2-manas ties it.
2. The same against the commercial APIs whose terms let me benchmark them (Gemini and Speechmatics). Not met: Gemini
   ties Kashgari on FLEURS, and both APIs tie it on Common Voice.
3. Kashgari below 3.1% WER on FLEURS. Not met: 4.53% under tr-norm-v1.

So I make no "most accurate" claim. Every comparison I do report is in `results/sealed_v4.json`, and
`scripts/score_sealed.py --check` rebuilds the ones against whisper-large-v3 from the published outputs.
