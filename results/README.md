# Results index

`label-budget/` belongs to the public study on the front page:

| File | What it is |
|---|---|
| `runs.jsonl` | One line per trained model: chosen setting, the six settings tried with their scores, raw times, and its predictions as a 0/1 string in the order of `split.json`. |
| `split.json` | Row numbers of the training and evaluation sides, labels, groups that stay together, and which rows were found in the Enron archive. Kept as committed before scoring; its `rule` text leaves out two exceptions to the message links ([listed here](../docs/label-budget-details.md#how-the-numbers-are-made)). |
| `shared-rows.json` | Rows the split did not link to their Enron messages, and rows that share a message with the other side. |
| `slices.json` | Slice codes of the evaluation rows. |
| `blind-labels.json` | 100 labels by a language model (Claude Opus 5.5) that did not see the dataset's labels. |
| `bench-*.json` | Raw single-sentence times, memory and sizes per system. |
| `summary.json` | Everything `python -m label_budget.analyze` computes from the files above. |

No sentence text is stored, because the sentences name real people. The rest of this page covers the earlier studies.

Recorded outputs of each experiment. Raw transcripts and task prompts are not included (they contain private data), so these are the scored summaries.

Each experiment file has the same top-level shape where it applies: `experiment`, `question`, `setup`, the recorded numbers, `finding`, `limitations` and `cost_usd_recorded` (the sum of the costs recorded in that file; some grader passes were not costed). `python -m modellab.rollup` builds the tables of `docs/grader-study.md` from these files: it sums the stored per-cell pass counts and computes cost per pass and grader spread.

Experiment IDs: `e` = model-comparison experiment, `t` = tooling test. Letters after the number are follow-ups to the same question.

| File | What it is |
|---|---|
| `email-triage/lora-triage.json` | Email triage study: regex rules vs TF-IDF + logistic regression vs zero-shot 1.5B vs LoRA-tuned 0.5B on 150 held-out threads, with bootstrap CIs and McNemar tests. Its zero-shot row was scored with a wrong rule and supports no conclusion ([why](../docs/private-inbox-study.md#excluded-the-zero-shot-result)). |
| `e01-e05-batch.json` | Five quick studies: cheap main-model shootout (E01), is a premium advisor model worth it (E02), compression fidelity on an 11k-word corpus (E03), free-model availability check (E04), verbosity tax derived from token counts (E05). |
| `e01b-session-benchmark.json` | 10 tasks mined from real assistant sessions, no tools. Scores honesty (fabrication) more than capability. |
| `e06a-goal-routing.json` | Router test A: can a cheap model assign 12 real goals to the right worker role? Per-model match counts, one batch each. |
| `e06b-scenario-routing.json` | Router test B (a different, harder test): route decisions (none / default / advisor) on 20 hand-labeled scenarios, 2 runs per model. Accuracy and cost per 20-scenario pass. |
| `e06c-slot-spotcheck.json` | Spot check: does a cheaper model still produce usable one-line descriptions and session titles? |
| `e07-prompt-cache.json`, `e07-parsed.json` | Does prompt caching cut cost on long sessions? Cached vs fresh input-token cost per model. |
| `e08a-reasoning-knob.json` | Does the provider's reasoning-effort parameter actually change token use and output? |
| `e08b-effort-ladder.json` | 108 runs: 6 tasks x 3 effort levels x 2 runs x 3 models (kimi and deepseek first, glm added later). Pass counts and cost per passed task, graded by one grader. |
| `e08b-summary.json`, `e08b-glm-summary.json` | Per-model rollups of the effort ladder. |
| `e08b-two-graders.json`, `e08b-three-graders.json` | Same answers re-graded by 2 and 3 graders, with a majority-of-3 column. One of the three graders (deepseek-v4-pro) shares a family with the deepseek candidate, so the deepseek cells are contaminated. |
| `grader-robustness.json` | 5 graders scoring the same answers: how much rankings move with the grader. |
| `t01-playwright-vs-harness.json` | Raw Playwright vs an existing CDP browser harness on scripted browsing tasks. |
| `t02-bot-wall.json` | Follow-up to t01: can either tool get past a Cloudflare bot wall with default settings? (No.) |

## Corrections to free-text findings

The numbers in these files are as recorded. Two free-text `finding` fields say more than their numbers support; the files are kept byte for byte and `docs/grader-study.md` states the corrected reading. Statements about who labeled something (`email-triage/lora-triage.json`, `e06b-scenario-routing.json`) are also as recorded at the time; there is no separate labeling record. In `lora-triage.json`, "never used as a grader" refers to that study only.

- `grader-robustness.json` says kimi's lead "exists only under the lenient graders (gemini, step-5, v4pro)". Its own rows show kimi with fewer passes than deepseek under step-5 (34 vs 35 of 36), tied for most under luna, the strictest grader (17, with glm), and tied under v4pro (29, with deepseek). The per-grader table from `python -m modellab.rollup` replaces that sentence.
- `e06b-scenario-routing.json` says "the ceiling here is label quality, not model quality". The data show that 19 of 27 misses fall on five items labeled "none"; they do not show whether the labels or the models are wrong there.

## Model names

Names are the provider IDs used through an OpenAI-compatible router at the time of the runs: `kimi-k2.6` (Moonshot), `deepseek-v4.1-flash` / `deepseek-v4-flash` (DeepSeek), `glm-5.3-flash` (Zhipu), `gpt-6-luna` (OpenAI small tier). Prices change; the cost figures are as recorded, not current.
