# The private inbox study

The study that started this repository: does a LoRA fine-tune sort the author's own mail better than a classic classifier? It found no detectable difference, and it was too small to find a moderate one. That is why the [public study](../README.md) exists.

**Result.** On 150 held-out threads the fine-tune was right 70.0% of the time and TF-IDF + logistic regression 68.0%: +2.0 points (95% CI -4.8 to +8.8; McNemar p = 0.70).

**Power.** The two systems disagreed on 27 of 150 threads. At that rate of disagreement, a test this size finds a true 5 point gap about 23% of the time, and needs a gap of about 10 points to find it 80% of the time.

![Accuracy and F1 with 95% bootstrap intervals for the existing regex filter, TF-IDF and the LoRA-tuned Qwen2.5-0.5B on 150 held-out threads, with the LoRA minus TF-IDF difference marked](email-triage.svg)

## Data

- 413 Gmail threads from one inbox, read from Gmail's list view in a browser: sender, subject and the preview line, no bodies, cut to 600 characters.
- Test set: the 150 newest, labeled "needs attention" (71) or "skip" (79). The [result file](../results/email-triage/lora-triage.json) from October 2026 says the author labeled them by hand. No labeling record (who, when, how) was kept with it, so nothing here can confirm that.
- Training set: the 263 older ones, labeled by an LLM from a written rubric, according to the same file. Which LLM: not recorded. No comparison with the test labels is on record.
- None of it is released. The scripts in `email_triage/` can run the same study on another mailbox; `pull.py` is a Gmail API route to such data and is not how these threads were collected.

## Results

| System | Acc (95% CI) | Precision | Recall | F1 (95% CI) | p50 / p95 latency | Train time |
|---|---|---|---|---|---|---|
| Always "skip" (majority class) | .527 | n/a | .000 | .000 | n/a | none |
| Existing regex rules¹ | .533 (.453-.613) | 1.000 | .014 | .028 (.000-.088) | n/a | n/a |
| TF-IDF + logistic regression | .680 (.600-.753) | .658 | .676 | .667 (.571-.748) | 1 / 7 ms² | 1.45 s |
| LoRA-tuned Qwen2.5-0.5B | .700 (.627-.773) | .691 | .662 | .676 (.576-.761) | 92 / 138 ms | 283 s |

| LoRA vs | Threads only LoRA got right | Threads only the other got right | Accuracy difference (95% CI) | Exact McNemar p |
|---|---|---|---|---|
| TF-IDF | 15 | 12 | +2.0 points (-4.8 to +8.8) | 0.70 |
| Regex rules | 46 | 21 | +16.7 points (+6.3 to +27.0) | 0.003 |

Intervals in the first table are percentile bootstraps over threads (2,000 resamples). In the second they are normal approximations for paired proportions.

The per-thread predictions are private, so the counts in the second table are derived: the stored accuracies and the stored McNemar p-value fit exactly one split for each row (`discordant_splits` in `email_triage/metrics.py`).

¹ Stored decisions of the author's regex mail filter. The existing filter caught 1 of 71 important emails. It is not in this repository, so this row can't be inspected or rerun.
² Recorded in whole milliseconds.

## Limits

- One inbox, 150 test threads with one labeler (according to the result file), one training seed.
- Settings (TF-IDF `C=4.0`; LoRA 4 epochs, learning rate 3e-4, rank 16) were set by hand. There was no validation split and no record of how they were picked, so tuning against the test set can't be ruled out.
- By the same record, training labels came from an LLM and test labels from a person. If the two follow different standards, the training labels are off by an unknown amount, at random or in one direction.
- Library versions of that run were not recorded.

## A row that should not be used

The same run scored a zero-shot Qwen2.5-1.5B-Instruct with a rule that compared only the first sub-token of "IMPORTANT" and "SKIP". The rule was wrong and has been replaced in `triage_binary.py`, but the private threads were not scored again. The stored numbers stay here for the record and support no conclusion:

| System | Acc (95% CI) | Precision | Recall | F1 (95% CI) | p50 / p95 latency |
|---|---|---|---|---|---|
| Zero-shot Qwen2.5-1.5B-Instruct (old scoring) | .447 (.367-.527) | .458 | .915 | .610 (.530-.682) | 1561 / 2076 ms |

## Run it on another mailbox

You need a JSONL with the fields `tid,name,from,subject,snippet,date,labels,split,gold,prod` and a `tid<TAB>0|1` label file for the training rows. `tests/fixtures/` has a synthetic example.

```bash
uv pip install -r requirements-pull.txt
GMAIL_TOKEN=token.json uv run python -m email_triage.pull RAW.jsonl 1500
uv run python -m email_triage.prepare RAW.jsonl DATA.jsonl --test-n 150 --prod-label "YOUR_FILTER_LABEL"
# label the messages listed in DATA.test-tids.txt by hand as GOLD.tsv (tid<TAB>0|1), then:
uv run python -m email_triage.prepare RAW.jsonl DATA.jsonl --test-n 150 --prod-label "YOUR_FILTER_LABEL" --gold GOLD.tsv

uv pip install -r requirements-train.txt
uv run python -m email_triage.baseline DATA.jsonl LABELS.tsv OUT_DIR
uv run python -m email_triage.triage_binary lora DATA.jsonl LABELS.tsv OUT_DIR
uv run python -m email_triage.make_results DATA.jsonl OUT_DIR results.json
```

Source of the numbers: [`results/email-triage/lora-triage.json`](../results/email-triage/lora-triage.json). Its `train` field says the labeling LLM was "never used as a grader"; that is meant for this study only, where nothing was graded by an LLM.
