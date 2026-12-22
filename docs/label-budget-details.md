# Label-budget study: every size, set and slice

Companion to the [README](../README.md). Gaps are LoRA minus the alternative in points of accuracy, with 97.5% intervals from a paired two-way bootstrap over sentence groups and training draws. Everything on this page except the first two rows of the second table is exploratory: many comparisons, no correction for their number.

## Other budgets

| Labels in total | LoRA minus TF-IDF | LoRA minus embeddings |
|---|---|---|
| 64 | +4.1 (-2.1 to +10.0) | -2.4 (-7.8 to +1.7) |
| 128 | +5.1 (-0.4 to +9.9) | -0.2 (-5.1 to +3.7) |
| 512 | +5.0 (+1.5 to +8.1) | +1.4 (-1.3 to +4.0) |

Five draws at 64 and 128, three at 512. With so few draws the intervals are rough.

## Other evaluation sets, 256 labels

| Evaluated on | Sentences | Always the larger class | TF-IDF | Embeddings | LoRA | LoRA minus TF-IDF | LoRA minus embeddings |
|---|---|---|---|---|---|---|---|
| All evaluation sentences (primary) | 2,404 | 53.4% | 71.4% | 75.4% | 76.3% | +4.9 (+2.7 to +7.0) | +0.8 (-0.6 to +2.3) |
| Found in the Enron archive (planned second look) | 1,481 | 50.8% | 75.2% | 79.4% | 79.9% | +4.7 (+1.8 to +7.3) | +0.5 (-1.5 to +2.3) |
| The dataset's own test file (exploratory) | 992 | 68.9% | 74.5% | 76.8% | 78.7% | +4.2 (-0.3 to +8.3) | +1.9 (-1.5 to +5.5) |

The dataset's own test file was already used by an early probe of TF-IDF and frozen embeddings, so it is not an independent check. It holds far fewer sentences labeled yes than the training file.

## Slices of the evaluation set, 256 labels

The slices were named in the [plan](../label_budget/PLAN.md) before scoring. "Labeled 1" is the share labeled as asking or proposing.

| Slice | Sentences | Labeled 1 | TF-IDF | Embeddings | LoRA | LoRA minus TF-IDF | LoRA minus embeddings |
|---|---|---|---|---|---|---|---|
| length: up to 8 words | 451 | 50% | 73.9% | 76.1% | 78.0% | +4.2 (-0.1 to +8.5) | +1.9 (-2.1 to +5.8) |
| length: 9 to 20 words | 1,321 | 50% | 71.1% | 74.9% | 75.6% | +4.5 (+2.2 to +6.8) | +0.7 (-1.0 to +2.5) |
| length: more than 20 words | 632 | 37% | 70.2% | 76.1% | 76.3% | +6.2 (+2.2 to +10.0) | +0.3 (-2.5 to +3.0) |
| question mark: no | 2,166 | 43% | 71.6% | 74.9% | 76.0% | +4.4 (+2.2 to +6.6) | +1.1 (-0.5 to +2.6) |
| question mark: yes | 238 | 77% | 69.2% | 79.7% | 78.4% | +9.2 (+3.2 to +15.1) | -1.3 (-6.2 to +3.0) |
| request cue: no | 1,767 | 34% | 69.1% | 75.0% | 75.5% | +6.4 (+3.3 to +9.4) | +0.5 (-1.5 to +2.5) |
| request cue: yes | 637 | 82% | 77.6% | 76.4% | 78.3% | +0.7 (-2.7 to +4.2) | +1.9 (-2.6 to +6.1) |
| found in Enron: no | 923 | 42% | 65.3% | 69.0% | 70.4% | +5.2 (+2.2 to +8.1) | +1.5 (-1.3 to +4.1) |
| found in Enron: yes | 1,481 | 49% | 75.2% | 79.4% | 79.9% | +4.7 (+1.8 to +7.3) | +0.5 (-1.5 to +2.3) |
| words seen on the training side: below the median | 1,146 | 39% | 71.7% | 77.2% | 77.4% | +5.7 (+2.8 to +8.6) | +0.2 (-1.6 to +2.1) |
| words seen on the training side: at or above the median | 1,258 | 54% | 71.1% | 73.8% | 75.2% | +4.1 (+1.7 to +6.5) | +1.4 (-0.4 to +3.3) |

What stands out:

- **Explicit cues.** With a cue ("please", "can you", "let me know", "let's"), all three systems score below the 82% that always answering yes would get. Without a cue, the two Qwen systems lead TF-IDF by about 6 points.
- **Source.** All three do worse on sentences that were not found in the Enron archive.
- **Shared misses.** On 149 of 2,404 sentences, every system was wrong in more than half of its ten draws. Some of these may be label errors. Three of them happened to be in the blind reading of 100; the other 146 have not been checked.

## How the numbers are made

- One line per trained model in [`runs.jsonl`](../results/label-budget/runs.jsonl), with the six settings tried, the chosen one and a 0/1 prediction for every sentence.
- `python -m label_budget.analyze` first checks the split and the predictions, then recomputes [`summary.json`](../results/label-budget/summary.json).
- Near repeats are on one side of the split and are resampled together. So are sentences linked by an Enron message or subject, with two exceptions:
  - 132 rows (40 for training, 92 for evaluation) were found in more than 10 archive files and were not linked. Through them, 57 rows share a message with a row on the other side: 28 for training, 29 for evaluation. This is a minimum, because at most 50 files were stored per sentence and 14 rows reached that.
  - Subjects with fewer than 8 letters or digits did not link messages. 282 other rows have such a subject, and 80 of them share it with a row on the other side. Many of these are probably unrelated messages.
- Leaving out the 29 evaluation rows changes neither reading: +5.1 (+2.9 to +7.1) points over TF-IDF and +0.9 (-0.5 to +2.3) over embeddings. This was computed after scoring and is not in the plan. All these rows are listed in [`shared-rows.json`](../results/label-budget/shared-rows.json). The archive paths behind them stay out of the repository.
- For sentences not found in the archive, the message is unknown, so two sentences of one message can be on different sides.
