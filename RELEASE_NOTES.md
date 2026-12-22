# Release notes

## v1.1.0

**New: the label-budget study.** With 256 labels in total, choosing settings included, a LoRA fine-tune of Qwen2.5-0.5B beat TF-IDF + logistic regression by 4.9 points of accuracy (97.5% interval 2.7 to 7.0) on 2,404 public email sentences. Against logistic regression on the same model's frozen embeddings the lead was 0.8 points (-0.6 to 2.3), below the 4 points set in advance as the smallest gap that matters.

- The plan was committed before any evaluation sentence was scored. Changes after the pilot are listed in it.
- Split, tuning record, predictions and raw timings are in `results/label-budget/`. The sentences are downloaded by hash and not stored.
- A blind reading of 100 labels by an AI reader disagreed with 17. The README says what that does to the result.

**Changed**

- The README is about this study. The private inbox study and the grader study have their own pages in `docs/`.
- The private study now gives its interval (+2.0 points, 95% CI -4.8 to +8.8) and its power, says that its data are 413 threads read from Gmail's list view, and no longer uses a zero-shot row that was scored with a wrong rule. It also says what is on record about who labeled its threads: the result file names the author for the test set and an unnamed LLM for the training set, and nothing else confirms either. v1.0.0 called the two systems "statistically tied".
- The grader study says what its own table shows: gemini-3.7-flash prefers kimi 35 to 11, claude-sonnet-5.5 prefers deepseek 32 to 18. An earlier sentence said kimi led only under lenient graders.
- Older result files were renamed and rewritten as plain records in commit `c532310`; their numbers were carried over.

**Checks**

- `reproduce.py --check` validates the split and the predictions, recomputes the summary, compares tables and headline numbers with the pages, and redraws the figures. CI runs it on Linux (Python 3.11 to 3.13) and Windows.

Commits written with an AI coding assistant carry a `Co-Authored-By: Claude` trailer.
