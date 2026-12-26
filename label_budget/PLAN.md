# Plan: with N labels in total, does fine-tuning a 0.5B model beat logistic regression?

Committed before any system was scored on the evaluation set. The date is only this repository's own commit date; no outside registry holds a copy. Changes after that are listed at the end with their reasons. Written by an AI agent (Claude Opus 5.5) as part of the AI-assisted work in this repository.

## Question

A team can afford N labeled sentences. Those N must cover everything, choosing settings included. Is it better to fine-tune a small LLM on them or to fit a logistic regression?

## Data

`Ask0729-fixed.txt` from the Parakweet EmailIntentDataSet (Apache-2.0): 3,657 sentences from emails, labeled 1 if the sentence asks for or proposes something. The sentences are downloaded by hash and not committed, because they name real people.

- **Source.** The dataset's wiki says Enron mail. That is not true of the whole file: some sentences mention products and dates from after 2010. Each sentence was searched in the CMU Enron archive (517,401 messages): 2,246 of the 3,657 were found. The rest are from other mail, or too short or too altered to match. The split records which ones were found.
- **Labels.** The dataset doesn't say who labeled it or how often labelers agreed. One AI reader labeled 100 sentences blind (two samples of 50, half labeled 1, half 0; two sentences came up in both) and disagreed with 17 (95% interval 11 to 26%). That sample is balanced by label, so it is not the error rate of the whole set. The 100 labels are in `results/label-budget/blind-labels.json`.
- **Split.** Sentences that nearly repeat each other, or come from the same Enron message or subject, are kept on one side. 1,200 rows are for training draws. All other rows are the evaluation set: 2,404 sentences, 1,120 labeled 1, 1,481 found in the Enron archive. The 53 pool rows that nearly repeat a row of the dataset's own test file are dropped.
- **What was seen before.** An early probe scored TF-IDF and frozen embeddings on the dataset's own test file, so that file is not used for the main result. The same probe trained on draws from this pool but scored no pool sentence. The settings grid below was fixed after that probe and before the pilot.

## Systems

| Name | What it is | Settings tried (first = default on ties) |
|---|---|---|
| TF-IDF | TF-IDF + logistic regression | word + character or word n-grams; C = 4, 1, 16 |
| Embeddings | Mean or last-token embedding of frozen Qwen2.5-0.5B + logistic regression | mean or last; C = 0.01, 0.001, 0.1 |
| LoRA | LoRA fine-tune of the same Qwen2.5-0.5B with a classification head | learning rate 3e-4 or 1e-4; 4, 2 or 6 epochs |

Each system tries six settings. It fits on 80% of its N labels and checks on the other 20%, picks the highest accuracy (ties: lower log loss, then first listed), and refits on all N. Always answering the larger class is shown for reference.

## Primary comparison

- **Size:** N = 256, ten random draws from the training side.
- **Two comparisons:** LoRA minus TF-IDF, and LoRA minus embeddings.
- **Metric:** accuracy on the evaluation set, averaged over draws. F1 is reported next to it.
- **Interval:** paired two-way bootstrap, 10,000 resamples, over groups of sentences and over draws. Level 97.5% each, so the two together keep 95%.
- **Smallest gap that matters: 4 points of measured accuracy.** Set before the pilot. Fine-tuning needs a far heavier setup, so a gain of one or two points would not pay for it. Wrong labels shrink what can be measured: if 17% of labels were flipped at random, a true 6 point gap would show as 4.
- **How the result is read, for each comparison:**
  - the interval is above 0: LoRA is better. If the whole interval is at least 4, the gain is also one that matters; otherwise its size is open.
  - the interval is below 0: LoRA is worse.
  - the interval contains 0 and stays below +4: no gain that matters.
  - anything else: undecided.

## Planned second look

The same comparison on the evaluation sentences found in the Enron archive, if there are at least 600. Whole messages are on one side of the split there. It is reported whatever it says and does not replace the primary result.

## Exploratory, and labeled so

- N = 64 and 128 with five draws each, and 512 with three. No claim about where curves cross.
- The dataset's own test file.
- Slices of the evaluation set at N = 256: length (up to 8 words, 9 to 20, more than 20), question mark or not, an explicit request cue or not (please, can/could/would/will you, let me know, let's), found in Enron or not, and share of words that occur on the training side (below or above the median).
- Training time, time per sentence, peak memory and size on disk, on one machine.

## Power

From a pilot that uses the training side only: four draws of 256, scored on the 364 training-side sentences that no pilot draw used (`python -m label_budget.pilot_power`). Main design: 2,404 sentences, ten draws, two comparisons.

| True gap (measured points) | LoRA against TF-IDF | LoRA against embeddings |
|---|---|---|
| 2 | 71% | 87% |
| 3 | 97% | over 99% |
| 4 | over 99% | over 99% |

Four draws say little about how much the gap moves from draw to draw; the estimate for that part came out as zero, which is surely too low. If the gap really moved by 3 points (standard deviation) between draws, power for a 4 point gap would be about 80%. That is above the 70% bar, so N = 256 stays the primary size.

In the pilot LoRA was 0.0 to 4.1 points above TF-IDF and between 2.5 below and 0.8 above embeddings, per draw. These are small samples from the training side and are not a result.

## Limits known in advance

- One dataset, one base model, one LoRA recipe. Sentences, not whole emails.
- Draws come from the same 1,200 rows, so the interval describes new draws from that set, and larger draws overlap more.
- Qwen may have seen Enron mail or this dataset during pretraining. That could help the two Qwen systems and can't be ruled out.
- Messages can't be recovered for sentences that are not in the Enron archive, so some sentences from one message may sit on both sides.

## Changes after the first commit

- After the pilot, before any evaluation sentence was scored: power filled in; draws at 512 cut from five to three, because one LoRA point took 22 to 65 minutes on a busy laptop and the whole run was to stay near 12 hours.

## Notes after scoring

The text above is unchanged. These notes say where it claims more than the code does.

- **2026-12-16, split.** "Sentences that ... come from the same Enron message or subject, are kept on one side" and "Whole messages are on one side of the split there" have exceptions. `data.py` does not link sentences found in more than 10 archive files (132 rows), or subjects with fewer than 8 letters or digits. As a result at least 57 rows (28 training, 29 evaluation) share an archive message with a row on the other side. Counts and the result without those evaluation rows are in `docs/label-budget-details.md`.
- **2026-12-16, label errors.** The 4 point threshold assumes wrong labels are spread at random. In the blind reading they lean one way: in 12 of 17 disagreements the dataset says 1 and the reader 0, in 5 the reverse.
