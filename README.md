# Model Lab

[![CI](https://github.com/aidankaras/model-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/aidankaras/model-lab/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**You can label 256 sentences. Is it better to fine-tune a small LLM on them or to fit a logistic regression?**

On public email sentences, a LoRA fine-tune of Qwen2.5-0.5B beat TF-IDF + logistic regression by +4.9 points (97.5% interval +2.7 to +7.0). But a logistic regression on the same model's frozen embeddings came within a point: LoRA's lead there was +0.8 points (97.5% interval -0.6 to +2.3). That whole interval is below 4 points, the smallest gap set in advance as worth having. The 4 points are a judgement: a gain of one or two would not pay for the heavier setup. Some of the labels are [disputed](#how-far-to-trust-this).

![Left: accuracy of three systems at 64, 128, 256 and 512 labels. Right: LoRA minus each alternative at 256 labels with 97.5% intervals. The gap to TF-IDF is above zero; the gap to frozen embeddings includes zero and stays below 4 points.](docs/label-budget.svg)

```bash
uv run python reproduce.py    # rebuilds the tables and figures from saved predictions; no key, no model
```

## The comparison

The task is sentence-level: does this sentence from an email ask for or propose something? It is not inbox triage. The data is the public [Parakweet EmailIntentDataSet](https://github.com/ParakweetLabs/EmailIntentDataSet): 2,404 sentences for evaluation, 1,200 to draw training sets from.

All labels count. The 256 include the ones used to choose settings: each system tries six settings on an inner 80/20 split, then trains on all 256. This is repeated for ten random draws. The [plan](label_budget/PLAN.md) fixed the size, both comparisons and the 4 point threshold before any evaluation sentence was scored.

| LoRA compared with | Accuracy gap in points (97.5% interval) | Reading under the plan |
|---|---|---|
| TF-IDF + logistic regression | +4.9 (+2.7 to +7.0) | better, size open |
| Embeddings + logistic regression | +0.8 (-0.6 to +2.3) | no gain that matters |

"Size open" means LoRA is better than TF-IDF, but the interval doesn't settle whether the gain reaches 4 points.

A planned second look at the 1,481 sentences found in the Enron mail archive gives the same reading: +4.7 and +0.5 points.

## Accuracy at each budget

| Labels in total | Draws | TF-IDF + logistic regression | Embeddings + logistic regression | LoRA fine-tune |
|---|---|---|---|---|
| 64 | 5 | 63.8% (F1 0.64) | 70.3% (F1 0.69) | 67.9% (F1 0.70) |
| 128 | 5 | 67.7% (F1 0.67) | 73.1% (F1 0.72) | 72.8% (F1 0.71) |
| 256 (planned) | 10 | 71.4% (F1 0.70) | 75.4% (F1 0.74) | 76.3% (F1 0.75) |
| 512 | 3 | 75.3% (F1 0.74) | 78.8% (F1 0.77) | 80.2% (F1 0.80) |

Always giving the larger class scores 53.4%. Only the 256 row was planned; the others are exploratory and can't show where two curves cross.

## What each option costs

| | TF-IDF + logistic regression | Embeddings + logistic regression | LoRA fine-tune |
|---|---|---|---|
| Training once on 256 sentences | 0.12 s | 34 s, nearly all embedding | 4.5 min |
| Trying six settings, then training | 0.29 s | 0.18 s once embedded | 17.2 min |
| One sentence, median / 95th percentile | 1.0 / 1.8 ms | 128.5 / 185.7 ms | 124.9 / 183.0 ms |
| Peak memory | 183 MB | 2.6 GB | 5.6 GB |
| Size on disk | 290 KB | 30 KB + 1.0 GB base model | 9 MB + 1.0 GB base model |

Measured on one laptop CPU (AMD Ryzen AI 7 350, no GPU), with PyTorch set to 8 threads. The six-settings row is the median of ten draws in the overnight run. LoRA's training time includes loading the model; the embeddings' doesn't. Embeddings ran in 32-bit arithmetic and LoRA with 16-bit autocast, so compare their times per sentence loosely.

Exploratory, not in the plan: the embeddings scored +4.0 points (97.5% interval +2.0 to +6.0) above TF-IDF without any fine-tuning. They still need the 1 GB model for every prediction. TF-IDF is about 120 times faster per sentence.

## Where they fail

Exploratory. When a sentence has an explicit cue such as "please" or "can you", TF-IDF scores close to LoRA (77.6% and 78.3%), though the interval of that gap still allows a LoRA lead of 4 points. Without a cue it falls 6.4 points behind. [All slices and sizes](docs/label-budget-details.md).

## How far to trust this

- **The labels are doubtful in places.** The dataset doesn't say who made them. One AI reader made 100 blind judgments (98 sentences, two of them twice), half on sentences labeled yes and half no, and disagreed with 17 (95% interval roughly 11 to 26%). Because that sample was balanced, 17% is not the error rate of the whole set, and a disagreement doesn't show which side is wrong. If labels were flipped at random, measured gaps would on average be smaller than the real ones: the lead over embeddings could then be larger than it looks. The disagreements may not be random: in 12 of the 17 the dataset says yes and the reader no, in 5 the reverse.
- **One dataset, one base model, one LoRA recipe.** A larger model, a GPU budget or another task could change the answer.
- **LoRA may have wanted more training.** In 5 of 10 draws it picked 6 epochs, the most on offer.
- **An early probe came before the settings.** It scored the two baselines on the dataset's own 992-row test file, and the settings grid was fixed after that.
- **The intervals cover new draws from the same 1,200 training rows and resampled evaluation sentences**, not a new dataset.
- **The source is mixed.** 2,246 of the 3,657 sentences in the file were found in the Enron archive. The others include mail from after 2010. The dataset's wiki gives other counts (4,213 training and 991 test sentences) than its files hold (3,657 and 992); this study uses the files, pinned by hash.
- **Some message context crosses the split.** Sentences found in more than 10 archive files were not linked to their messages, so at least 57 of the 3,604 rows share a message with a row on the other side ([details](docs/label-budget-details.md#how-the-numbers-are-made)).
- **Pretraining overlap is possible.** Qwen may have seen Enron mail or this dataset. That could help both Qwen systems; it was not measured.
- **The plan's date is only a commit date.** No outside registry holds it.

## Earlier studies

- [The private inbox study](docs/private-inbox-study.md) is why this one exists. On 150 of the author's mail threads, LoRA beat TF-IDF by 2.0 points (95% interval -4.8 to +8.8). With systems that disagree as often as these two did, a test that small (two-sided exact McNemar at 5%) finds a true 5 point gap about 23% of the time.
- [The grader study](docs/grader-study.md): five LLM graders scored the same answers, and the winning model changed with the grader.

## Check it or rerun it

```bash
uv run python reproduce.py --check                      # what CI runs
uv pip install -r requirements-train.txt                # only for retraining
uv run python -m label_budget.data download             # fetches the sentences and checks their hash
uv run python -m label_budget.run OUT --n 64 --draw 0   # retrains one point of each system on a CPU
```

| Path | What it is |
|---|---|
| `label_budget/` | Plan, data split, the three systems, statistics, this page's tables and figure |
| `results/label-budget/` | Split, predictions, tuning record, raw timings |
| `email_triage/`, `modellab/` | Code of the two earlier studies |
| `reproduce.py`, `tests/` | The check behind the numbers, and tests that make it fail |

**How this was made.** An AI agent (Claude Opus 5.5) wrote the plan, code and text of the label-budget study and ran it. Commits carry a `Co-Authored-By` line. For the private study, the stored result file says the author labeled the 150 test threads by hand and an LLM the 263 training threads. It doesn't name the LLM, and [nothing else confirms either](docs/private-inbox-study.md#data).

MIT, see [LICENSE](LICENSE). The sentences belong to the dataset (Apache-2.0) and are not stored here, because they name real people.
