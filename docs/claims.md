# Claims and where each number comes from

This file pairs every number in the README with the file that holds it and the command that rebuilds it. Unless a
row says otherwise, WER is in percent after tr-norm-v1, and an interval is the 95% paired block bootstrap interval
on the WER difference in points (ours minus theirs).

## Normalization (Section 1)

Doruk Dumlu measured the five rows below with the Open ASR Leaderboard's own scoring code. His gist reruns them, and
it needs no GPU.

```bash
# the example sentence, with v set to tr-norm-v1 and then tr-norm-v2
python -c "from tsa.text.normalize import normalize; print(normalize(s, version=v))"
```

| Claim | Value | Source |
|---|---|---|
| whisper-large-v3-turbo on FLEURS tr test, Whisper's basic normalizer, plain WER | 7.03 | Dumlu (2026a), table 1 |
| Same, the board's multilingual path | 4.41 | same |
| Same path, without writing digits as words | 4.98 | Dumlu (2026a), table 2 |
| Turkish casing alone on that path | 4.33, so 0.08 points | Dumlu (2026a), table 3 |
| All six Turkish fixes, turbo and whisper-medium | 3.94 and 6.29, from 4.41 and 6.82 | same |

## Worked example (Section 3)

| Claim | Value |
|---|---|
| Clip | FLEURS test `7863199354759930199` |
| Output | `results/hyps/fleurs_tr_test.json.gz` |
| Reference | `scripts/fetch_refs.py` |
| Alignment | jiwer, after tr-norm-v1 on the output and the reference |
| Reference words | 12 |
| whisper-large-v3: substitutions, deletions, insertions | 2, 0, 0, so 16.7% WER on the sentence |
| Kashgari and Bitig | 0 errors |
| The *tüfeği ile* example in Section 5 | FLEURS clip `6287505816645827074`, same files |

## Sealed test sets

```bash
python scripts/fetch_refs.py
python scripts/error_analysis.py   # the whisper-large-v3 WER per set
python scripts/score_sealed.py --refs refs --speakers <file> --check   # exits 1 if any number below differs from results/sealed_v4.json
```

| Claim | Value | File and field |
|---|---|---|
| FLEURS WER, Kashgari, Bitig, whisper-large-v3 | 4.53, 4.69, 6.05 | `results/sealed_v4.json` sets.fleurs_tr_test.wer, `results/error_analysis.json` |
| Common Voice WER | 5.39, 6.09, 7.90 | same, cv17_tr_test |
| Parliament WER | 6.60, 9.48, 9.59 | same, worldspeech_tr_heldout |
| MediaSpeech WER | 11.28, 10.16, 11.21 | same, mediaspeech_tr |
| Kashgari against whisper-large-v3, FLEURS | −1.53 [−1.98, −1.09] | comparisons."Kashgari Large 1.0"."whisper-large-v3 (sealed run)" |
| Bitig against whisper-large-v3, FLEURS | −1.37 [−1.85, −0.91] | same, Bitig |
| Kashgari against whisper-large-v3, Common Voice | −2.51 [−3.10, −1.96] | same, cv17_tr_test |
| Bitig against whisper-large-v3, Common Voice | −1.81 [−2.35, −1.30] | same |
| Kashgari against whisper-large-v3, Parliament | −2.99 [−3.31, −2.61] | same, worldspeech_tr_heldout |
| Bitig against whisper-large-v3, Parliament, a tie | −0.12 [−0.42, 0.11] | same |
| Kashgari against whisper-large-v3, MediaSpeech, a tie | 0.07 [−0.87, 1.01] | same, mediaspeech_tr |
| Bitig against whisper-large-v3, MediaSpeech | −1.05 [−1.63, −0.43] | same |
| Kashgari minus Bitig, FLEURS, a tie | −0.16 [−0.48, 0.17] | sets.fleurs_tr_test.kashgari_minus_bitig |
| Kashgari minus Bitig, Common Voice | −0.70 [−1.09, −0.32] | sets.cv17_tr_test.kashgari_minus_bitig |
| Kashgari minus Bitig, Parliament | −2.88 [−3.17, −2.55] | sets.worldspeech_tr_heldout.kashgari_minus_bitig |
| Kashgari minus Bitig, MediaSpeech | 1.12 [0.27, 1.99] | sets.mediaspeech_tr.kashgari_minus_bitig |
| Comparisons that pass after Holm, Kashgari | 39 of 52 | verdicts."Kashgari Large 1.0".passed_after_holm |
| Comparisons that pass after Holm, Bitig | 38 of 52 | verdicts."Bitig Large 1.0".passed_after_holm |
| Kashgari against Gemini 3.5 Transcribe, FLEURS, a tie | 0.22 [−0.29, 0.71] | comparisons, FLEURS, Gemini row |
| Kashgari against the systems it ties on Common Voice | Speechmatics −0.13 [−0.71, 0.44], balbal-v2-manas 0.22 [−0.28, 0.73], Gemini −0.50 [−1.15, 0.16] | comparisons, cv17_tr_test |
| No pre registered claim was met | T1, T2 and T3 all false | verdicts, and `docs/protocol.md` |
| Open models ahead of Kashgari on MediaSpeech, and ties | 6 ahead, 3 tie | comparisons, mediaspeech_tr, both block intervals above zero for ahead |
| Both models against both Kroko models on FLEURS, Common Voice and parliament | every interval wholly below zero, all pass after Holm | comparisons, the two Banafo/Kroko-ASR rows |
| Kashgari minus Kroko 64, MediaSpeech | 1.20 [0.40, 2.06] | comparisons, mediaspeech_tr, Kroko-TR-Community-64 row |
| Bitig minus Kroko 64, MediaSpeech, a tie | 0.08 [−0.55, 0.78] | same, Bitig |
| Kroko 128 gives no text on Common Voice clips of 2 s or less | 716 of 716, WER 100.0 | `results/kroko_cv17_length_view.json` 2.0s_or_less |
| Common Voice clips over 2 s, Kroko 128 against Kashgari (not pre registered) | 25.84 against 5.58 on 1,284 clips | same, over_2.0s |

## Errors by type

Rebuild with `python scripts/error_analysis.py`. Values are errors per 100 reference words, so the classes of one
system add up to its WER.

| Claim | Value | File and field |
|---|---|---|
| Kashgari outputs written lowercase without punctuation on MediaSpeech | 614 of 1,000 | `results/error_analysis.json` sets.mediaspeech_tr."kashgari-large-v1.0".lowercase_outputs |
| Errors that compound spacing explains, Kashgari on MediaSpeech | 3.04 of 11.28 | same, compound |
| Same for whisper-large-v3 and Bitig | 0.88 and 0.86 | same |
| Kashgari against whisper-large-v3, four sets pooled: deleted, suffix and other errors | −0.87, −0.40 and −0.43 per 100 words | `results/error_analysis.json` all_sets |
| Deleted words on MediaSpeech, Kashgari and whisper-large-v3, so about 0.84 of the pooled 0.87 | 1.90 and 4.17 per 100 words, on 29,713 of 80,237 words | same, sets.mediaspeech_tr, deleted and ref_words |
| Kashgari against whisper-large-v3 on MediaSpeech: inserted and other errors | 3.47 against 1.87, 4.05 against 3.10 | same, sets.mediaspeech_tr |
| Kashgari's gain on FLEURS by class: inserted, other, suffix | 0.66, 0.59 and 0.30 of 1.53 | same, sets.fleurs_tr_test |
| Same on Common Voice: other | 1.41 of 2.51 | same, sets.cv17_tr_test |
| Same on parliament: other, inserted, suffix | 1.47, 0.75 and 0.68 of 2.99 | same, sets.worldspeech_tr_heldout |
| MediaSpeech references are lowercase without punctuation, and no reference in the four sets splits suffixes off words | 0 of 1,000 MediaSpeech references hold an uppercase letter or punctuation | the references fetched by `src/tsa/eval/testsets.py`, not shipped |

## Outside boards

Each board's maintainers measured and published these figures, and we only copied them here.

| Claim | Value | File |
|---|---|---|
| TurkASR-Bench, num setting, 35 models (board of 11 Dec), 5,200 utterances: Bitig 1st, Kashgari 5th | 12.04 and 12.37 | `results/boards/turkasr_bench_2026-12-11.json` |
| The board's own bootstrap separates neither Bitig from turkmedstt-medical (3rd) nor turkmedstt-medical from Kashgari. It has no rows yet for the two Kroko models in 2nd and 4th place | both pairs not significant | same, adjacent_pairs_top5 and note |
| COSMOS, real calls, 19 systems: Kashgari 8th and first among open models | 22.25, next open model 22.34 | `results/boards/cosmos_2026-12-09.json` |
| COSMOS, Bitig | 24.43, 12th | same |
| The seven systems ahead of Kashgari on COSMOS are closed | six APIs and one system the board lists as its own | same, type |

## Overlap with training audio

These come from the audio fingerprint check described on the model cards, which this repo does not ship.

| Claim | Value | Source |
|---|---|---|
| MediaSpeech test clips found in training audio | 1 for Kashgari, 4 for Bitig | the Results section of each model card |
| MediaSpeech WER without those clips | Kashgari 11.27 against 11.21, Bitig 10.18 against 11.23 | same |

## Speed

| Claim | Value | File |
|---|---|---|
| CTranslate2 float16 weights | 3.09 GB | `results/speed.json` weights |
| T4 throughput, whisper-large-v3 architecture, float16 | RTF 0.045 | kaggle_t4 |
| Cost of int8_float16 on an earlier fine tune of the same architecture | 0.29 [−0.06, 0.73] points | kaggle_t4.int8_cost |
| RTX 4050 laptop, int8_float16, Kashgari and whisper-large-v3 | RTF 0.081 and 0.081 | laptop_rtx_4050 |

## Paper: scarcity, the two lines and relative change

Published dataset sizes are other people's figures, and `results/public_data.json` says exactly where each one was
published.

| Claim | Value | File |
|---|---|---|
| Whisper training hours, English and Turkish speech recognition | 438,218 and 4,333, Turkish about 1% (4,333 / 438,218 = 0.99%) | `results/public_data.json` (Radford et al., 2023, Figure 3) |
| Common Voice 17 validated hours, Turkish and English | 117.28 (1,588 speakers) and 2,614.76 | same (Mozilla cv-dataset stats file) |
| ISSAI Turkish Speech Corpus | 218.2 h | same (Mussakhojayeva et al., 2023) |
| FLEURS per language | about 12 h | same (Conneau et al., 2023) |
| Kashgari WER lower than whisper-large-v3 decoded the same way | 25.1%, 31.8% and 31.2% on FLEURS, Common Voice and parliament (6.05 to 4.53, 7.90 to 5.39, 9.59 to 6.60) | `results/paper_analysis.json` wer_by_normalizer |
| Bitig WER lower than whisper-large-v3 decoded the same way | 22.5%, 22.9% and 9.4% on FLEURS, Common Voice and MediaSpeech (6.05 to 4.69, 7.90 to 6.09, 11.21 to 10.16) | same |
| Kashgari minus Bitig, FLEURS | −0.16 [−0.48, 0.17] | `results/sealed_v4.json` sets.fleurs_tr_test.kashgari_minus_bitig |
| Kashgari minus Bitig, Common Voice 17 | −0.70 [−1.09, −0.32] | same, cv17_tr_test |
| Kashgari minus Bitig, parliament | −2.88 [−3.17, −2.55] | same, worldspeech_tr_heldout |
| Kashgari minus Bitig, MediaSpeech | 1.12 [0.27, 1.99] | same, mediaspeech_tr |
| APIs on read speech: no API significantly better than either model | Gemini ties both on FLEURS and Common Voice, Speechmatics trails both on FLEURS and ties both on Common Voice | `paper/tables/comparisons.tex` from `results/sealed_v4.json` |
