# Release notes

## v1.1.0

**New: the label-budget study.** With 256 labels in total, choosing settings included, a LoRA fine-tune of Qwen2.5-0.5B beat TF-IDF + logistic regression by 4.9 points of accuracy (97.5% interval 2.7 to 7.0) on 2,404 public email sentences. Against logistic regression on the same model's frozen embeddings the lead was 0.8 points (-0.6 to 2.3), below the 4 points set in advance as the smallest gap that matters.

- The plan was committed before any evaluation sentence was scored. Changes after the pilot are listed in it.
- Split, tuning record, predictions and raw timings are in `results/label-budget/`. The sentences are downloaded by hash and not stored.
- As a check of label quality, a language model labeled 100 rows blind and disagreed with the dataset on 17. The README's limitations say what that means for the result.

**Changed**

- The README is about this study. The private inbox study and the grader study have their own pages in `docs/`.
- The private study reports its interval (+2.0 points, 95% CI -4.8 to +8.8), its power and the limits of its labels. This replaces the "statistically tied" of v1.0.0. Its zero-shot result is excluded, because the scoring rule was not valid.
- The grader study corrects the claim that kimi led only under lenient graders: gemini-3.7-flash passed kimi 35 to 11, claude-sonnet-5.5 passed deepseek 32 to 18.
- Older result files were renamed and rewritten as plain records in commit `c532310`; their numbers were carried over.

**Checks**

- `reproduce.py --check` validates the split and the predictions, recomputes the summary, compares tables and headline numbers with the pages, and redraws the figures. CI runs it on Linux (Python 3.11 to 3.13) and Windows.
