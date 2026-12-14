# Model Lab

[![CI](https://github.com/aidankaras/model-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/aidankaras/model-lab/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Two small studies of tools the author uses: does a LoRA fine-tune of a small language model sort email better than a TF-IDF classifier, and how much does the choice of LLM grader change a model comparison?

On 150 held-out emails hand-labeled by the author, the fine-tune was right 70.0% of the time and TF-IDF 68.0%, a difference of +2.0 points (95% CI -4.8 to +8.8; McNemar p = 0.70) that a test set this small cannot tell apart from zero.

![Accuracy and F1 with 95% bootstrap intervals for the existing regex filter, TF-IDF and the LoRA-tuned Qwen2.5-0.5B on 150 hand-labeled emails, with the LoRA minus TF-IDF difference marked](docs/email-triage.svg)

```bash
uv run python reproduce.py    # Python 3.11+ and uv; no API key, no model downloads, a few seconds
```

**Built with** Python, scikit-learn, PyTorch, Hugging Face Transformers and PEFT, uv, pytest, ruff and GitHub Actions. The statistics, checks and charts use only the standard library.

**What it shows about the engineering**

- The README's tables and headline numbers are checked against the data. [`reproduce.py`](reproduce.py) rebuilds the result tables from [`results/`](results/), recomputes the numbers that can be derived from them, redraws both figures, and with `--check` fails CI when one of those numbers or a figure differs. It is a text match, so a stale number elsewhere in a sentence is not caught ([Development](#development)). [`tests/test_reproduce.py`](tests/test_reproduce.py) shows it fails on a changed README number, figure or result file.
- The paired comparison is recovered from summary counts. The per-email predictions are private, so [`discordant_splits`](email_triage/metrics.py) finds the only split of disagreements (15 to 12) that fits the stored accuracies and McNemar p = 0.7011, and `acc_diff_ci` turns it into the interval above.
- CI runs ruff, the offline tests and the check on Ubuntu (Python 3.11 to 3.13) and Windows ([`ci.yml`](.github/workflows/ci.yml)), from dependencies locked in [`uv.lock`](uv.lock). [`tests/test_privacy.py`](tests/test_privacy.py) fails the build on any email address outside `example.com` and `acme.com`, or on a listed private name (stored as hashes).

## Email triage

**Question.** Does a LoRA fine-tune of a small language model triage email better than a classic text classifier, and is it worth the extra training time and latency?

**Data.** Binary "needs attention / skip" text classification on 150 held-out real emails, hand-labeled by the author (71 important, 79 not). The split is by time: systems train on the 263 older emails and are tested on the 150 newest. Model input is the sender, subject and Gmail snippet (no bodies), cut to 600 characters. The 263 training labels were made by an LLM from a written rubric. Data is not released for privacy. Training and inference ran on a CPU laptop with no API spend; the cost of the LLM that labeled the training set was not recorded. The fine-tuning code uses PyTorch, Hugging Face Transformers and PEFT; the baseline uses scikit-learn.

| System | Acc (95% CI) | Precision | Recall | F1 (95% CI) | p50 / p95 latency | Train time |
|---|---|---|---|---|---|---|
| Always "skip" (majority class) | .527 | n/a | .000 | .000 | n/a | none |
| Existing regex rules¹ | .533 (.453-.613) | 1.000 | .014 | .028 (.000-.088) | n/a | n/a |
| TF-IDF + logistic regression | .680 (.600-.753) | .658 | .676 | .667 (.571-.748) | 1 / 7 ms² | 1.45 s |
| LoRA-tuned Qwen2.5-0.5B | .700 (.627-.773) | .691 | .662 | .676 (.576-.761) | 92 / 138 ms | 283 s |

Intervals: 95% percentile bootstrap over emails, 2000 resamples. Paired comparisons against LoRA (the accuracy-difference interval is a normal approximation for paired proportions, not a bootstrap):

| LoRA vs | Emails only LoRA got right | Emails only the other got right | Accuracy difference (95% CI) | Exact McNemar p |
|---|---|---|---|---|
| TF-IDF | 15 | 12 | +2.0 points (-4.8 to +8.8) | 0.70 |
| Regex rules | 46 | 21 | +16.7 points (+6.3 to +27.0) | 0.003 |

The per-email predictions are private, so the discordant counts and differences above are derived: the stored accuracies and exact McNemar p-value fit exactly one split for TF-IDF and one for the rules. `reproduce.py` does the derivation; `email_triage.metrics.acc_diff_ci` gives the interval, and new runs of `make_results` write it directly.

¹ Stored decisions of the author's existing regex mail filter. The rules are part of a private mail setup and are not in this repo, so this row cannot be inspected or rerun here.
² Latency was recorded in whole milliseconds, so the TF-IDF median is only known to be about 1 ms.

**Answer.**

- LoRA and TF-IDF disagree on 27 of 150 emails, split 15 to 12. The interval for the difference runs from -4.8 to +8.8 points, so the data are consistent with no gain and with a gain of several points, and they exclude a LoRA advantage above 8.8 points. At this data size, the fine-tune shows no measurable benefit for about 200 times the training time (283 s against 1.45 s) and a median latency of 92 ms against about 1 ms. Whether more labeled data would separate them is untested: there is no learning curve.
- The existing regex filter caught 1 of 71 important emails. It flags 1 email of 150 as important and scores above the majority class only because of that one hit; as a filter for important mail it does almost nothing, so beating it is a low bar.
- The numbers came from these scripts (`email_triage/baseline.py`, `email_triage/triage_binary.py`, `email_triage/make_results.py`) on the private data. Library versions for that run were not recorded; `requirements-train.txt` now pins a stack, and new runs write installed versions into each predictions file. Since that run, the zero-shot scoring, the latency timing span and the p95 rule (now nearest rank) have changed; the LoRA, TF-IDF and rules accuracy numbers do not depend on those changes. Source: [`results/email-triage/lora-triage.json`](results/email-triage/lora-triage.json).

**The stale zero-shot row.** The same run also scored a zero-shot Qwen2.5-1.5B-Instruct. It is left out of the table and figure above because it was scored with an earlier method that compared only the first sub-token of "IMPORTANT" and "SKIP" at threshold 0. The script now scores the full label words and also reports a train-calibrated threshold, but rerunning it needs the private emails, which are not in this repo. Its stored numbers:

| System | Acc (95% CI) | Precision | Recall | F1 (95% CI) | p50 / p95 latency | Train time |
|---|---|---|---|---|---|---|
| Zero-shot Qwen2.5-1.5B-Instruct (old scoring) | .447 (.367-.527) | .458 | .915 | .610 (.530-.682) | 1561 / 2076 ms | none |

It called 142 of 150 emails important (77 false positives, 2 true negatives), which puts its accuracy below the majority class. Against LoRA the exact McNemar p is < 0.001, but 24 discordant splits fit that stored value, so no paired difference is given. Zero-shot timing in that run excluded tokenization while the other systems included it.

## Grader study: the same answers under five LLM graders

**Question.** Which low-cost LLM gives the most passed tasks per dollar, and how much does the answer depend on the LLM that grades it?

**Setup.** Three low-cost models answered 6 planning tasks (plan, delegation brief, debug triage, cost judgment, 3-way choice, verify before reporting) at 3 reasoning-effort levels, 2 runs each: 108 runs, one-shot, no tools. Each answer passes or fails; fabrication is an automatic fail. The headline metric is candidate spend divided by passed tasks (undefined at zero passes; grader spend excluded). Pass counts are raw counts from LLM graders, without intervals. The runs happened in a separate harness that is not in this repo; `python -m modellab.rollup` builds these tables from the committed result files.

![Passes out of 36 for kimi-k2.6, deepseek-v4.1-flash and glm-5.3-flash under five LLM graders, rows sorted by kimi minus deepseek, from kimi ahead by 24 under gemini-3.7-flash to deepseek ahead by 14 under claude-sonnet-5.5](docs/grader-passes.svg)

**Answer.** The LLM chosen as grader changed which model looked best. Five LLM graders scored the same 72 kimi and deepseek answers (three of them also scored glm's 36): gemini-3.7-flash passed 35 of kimi-k2.6's 36 answers and 11 of deepseek-v4.1-flash's, while claude-sonnet-5.5 passed 18 and 32. glm-5.3-flash had the lowest cost per passed task under each of the three graders that scored all three models ($0.0006 to $0.0010), and kimi-k2.6 the highest under all five.

The same answers under each of five graders (passes out of 36, cost per pass):

| Grader | kimi-k2.6 | deepseek-v4.1-flash | glm-5.3-flash |
|---|---|---|---|
| gpt-6-luna | 17/36, $0.0129 | 14/36, $0.0015 | 17/36, $0.0009 |
| gemini-3.7-flash | 35/36, $0.0063 | 11/36, $0.0019 | 16/36, $0.0010 |
| deepseek-v4-pro | 29/36, $0.0075 | 29/36 (same family), $0.0007 | 26/36, $0.0006 |
| claude-sonnet-5.5 | 18/36, $0.0122 | 32/36, $0.0007 | not graded |
| step-5-preview | 34/36, $0.0064 | 35/36, $0.0006 | not graded |

Under the first grader (gpt-6-luna) and under the majority of three graders:

| Model | Passed, luna | $/pass, luna | Passed, majority of 3 | $/pass, majority | Grader spread per cell |
|---|---|---|---|---|---|
| kimi-k2.6 | 17/36 | $0.0129 | 29/36 | $0.0075 | 5-7 of 12 |
| deepseek-v4.1-flash | 14/36 | $0.0015 | 16/36 (contaminated) | $0.0013 | 6-7 of 12 |
| glm-5.3-flash | 17/36 | $0.0009 | 17/36 | $0.0009 | 2-4 of 12 |

The spread is the largest minus smallest pass count among luna, gemini-3.7-flash and deepseek-v4-pro on each 12-run cell. "Contaminated": one of the three graders, deepseek-v4-pro, is from the same family as the deepseek candidate.

What this says:

- Which model passes more depends on the grader. kimi has the most passes (or ties for most) under luna, gemini and deepseek-v4-pro; deepseek has more than kimi under sonnet and step-5, which did not grade glm. On a single cell, kimi at low effort got 4/12 from sonnet and 12/12 from gemini.
- The majority-of-three column inherits this: two of its three graders pass kimi far more often than luna does (gemini 35, deepseek-v4-pro 29, luna 17), so kimi leads there (29/36). It is not a cleaner answer than any single grader.
- The cost ranking is steadier than the quality ranking: kimi costs the most per pass under every grader, and glm the least under every grader that scored it alongside both others. glm was not graded by sonnet or step-5.
- No grader in this repo is checked against human judgement, so none of these pass counts is known to be right. The per-answer texts and verdicts are not committed, so this README cannot show the individual answers on which the graders disagreed.
- Reasoning effort: raising effort from low to high did not raise pass counts consistently (out of 12 under gpt-6-luna: kimi 5/5/7, deepseek 4/7/3, glm 7/5/5). For kimi, mean output tokens fell from 1,079 at low to 943 at high in these runs, so the setting may not have reached it.

## Other experiments

Each has its own result file:

| Experiment | Finding | Source |
|---|---|---|
| Reasoning-effort setting (kimi, 1 prompt, 2 runs per level) | Mean output rose from 474 tokens at low to 930 at high; the two medium runs were 286 and 991. In the effort ladder above, kimi's mean output went the other way (1,079 at low, 943 at high), so this does not settle whether the setting reaches kimi. | [`e08a-reasoning-knob.json`](results/e08a-reasoning-knob.json) |
| Router test A: goal to worker role (12 goals, 3 models) | gpt-6-luna 12/12, glm-5.3-flash 12/12, deepseek-v4-flash 11/12. One rater, one batch each. | [`e06a-goal-routing.json`](results/e06a-goal-routing.json) |
| Router test B: route decision (20 hand-labeled scenarios, 2 models, 2 runs each) | Mean accuracy gpt-6-luna 0.675, deepseek-v4-flash 0.650. 19 of the 27 misses are on five items labeled "none" where both models answered "default"; the label definition for "none" is ambiguous. | [`e06b-scenario-routing.json`](results/e06b-scenario-routing.json) |
| Session-mined benchmark (10 tasks, no tools) | glm 10/10, deepseek 10/10, kimi 7/10 (three answers asserted specifics it could not verify). Without tools, a pass mostly means the answer did not invent specifics. | [`e01b-session-benchmark.json`](results/e01b-session-benchmark.json) |
| Prompt caching, two 7-turn sessions on glm | Caching fired but saved only 21% and 35% of input cost, because cached input on glm is only about 1.6x cheaper than fresh input (6.7x on deepseek, not run). | [`e07-prompt-cache.json`](results/e07-prompt-cache.json) |
| Quick studies E01-E05 | Cheap-model shootout (10 tasks, 3 models, one run plus a rerun of 7 tasks, one grader), advisor-model check (5 tasks, 2 models, one run; unresolved: the two graders disagreed and one graded itself), compression fidelity (one text, 3 models, one grader pass), free-model availability (a price check, no runs), output-length cost (derived from the effort-ladder token counts). | [`e01-e05-batch.json`](results/e01-e05-batch.json) |
| Browser tooling (T01, T02) | Scripted Playwright and an agent-driven browser gave identical outputs on 3 tasks; neither got past a Cloudflare bot wall with default settings. | [`t01`](results/t01-playwright-vs-harness.json), [`t02`](results/t02-bot-wall.json) |

Every result file, and what the model names refer to, is described in [`results/README.md`](results/README.md). Recorded spend across all result files is $0.61; some grader passes have no recorded cost.

## What this does not show

- **Email.** One labeler for the 150 test emails; accuracy intervals are about ±7 to 8 points wide. One LoRA run (seed 0), so its run-to-run variance is unknown. Hyperparameters (TF-IDF `C=4.0`, n-gram and `min_df` settings; LoRA 4 epochs, learning rate 3e-4, rank 16) were set by hand with no validation split and no record of how, so some tuning against the test set cannot be ruled out. The 263 training labels come from an LLM, and how often they agree with the author's own labels was never measured; that agreement caps what any system trained on them can reach. The zero-shot row is stale and the regex row cannot be inspected. Latencies are for one CPU machine.
- **Model comparison.** All grading is by LLMs, with no human check. Each cell has 12 graded answers (6 tasks x 2 runs). Per-answer verdicts are not published, so agreement statistics cannot be computed and the majority column cannot be recomputed from scratch. Task prompts, answers and the harness are private, so none of these experiments can be rerun from this repo. Input tokens per run differ by model on identical tasks (about 4.2k for kimi, 7.4k for deepseek, 11.9k for glm) and the repo does not record why. The ladder file lists two more limits: the grader's verdict letters were parsed from its text output approximately, and the debug-triage task failed in every cell under luna, so luna could pass at most 30 of 36 answers per model. Luna gives the fewest passes of any grader in total; whether the other graders also failed that task is not recorded. Most of the other experiments have a single grader or rater and one or two runs, and their task sets range from one prompt (E08a, E06c) to 20 scenarios (E06b). Treat all model-comparison results as indicative.
- **Names and prices** are provider IDs and prices as recorded at run time through an OpenAI-compatible router; they will go stale.

## How it works

The experiments ran on private data (the emails) and in a private harness (the LLM runs). What they produced is committed under `results/`, and the README's tables and figures are rebuilt from those files.

```mermaid
flowchart LR
    emails["Private emails and labels<br/>(not in this repo)"] --> train["email_triage/<br/>baseline.py, triage_binary.py,<br/>make_results.py"]
    harness["Private LLM harness<br/>(not in this repo)"] --> res
    train --> res["results/*.json<br/>counts, scores, costs"]
    res --> rep["reproduce.py<br/>uses metrics.py and rollup.py"]
    rep --> readme["README tables and numbers"]
    rep --> figs["docs/*.svg via chart.py"]
    rep -->|"CI runs it with --check: a checked number or figure that differs fails"| ci["GitHub Actions"]
```

| Path | What it is |
|---|---|
| `reproduce.py` | Rebuilds the README tables from `results/`, redraws `docs/`, runs the fixture demo; `--check` for CI. |
| `email_triage/` | The email study: Gmail export (`pull.py`), dataset preparation and time split (`prepare.py`), TF-IDF baseline (`baseline.py`), LoRA and zero-shot (`triage_binary.py`), metrics, bootstrap, McNemar, the discordant-split derivation and the paired difference (`metrics.py`), results assembly (`make_results.py`) and chart (`chart.py`). |
| `modellab/` | Cost per pass and grader/candidate family checks (`scoring.py`), the README tables (`rollup.py`), the grader chart (`chart.py`). |
| `results/` | Committed result records; see [`results/README.md`](results/README.md). |
| `docs/` | The two figures, generated by the chart modules and compared byte for byte by `reproduce.py --check`. |
| `tests/` | Offline tests, a 20-email synthetic fixture, and a privacy test that fails on real addresses or private names. |

Commits written with an AI coding assistant carry a `Co-Authored-By: Claude` trailer, so `git log` and `git blame` show which lines came from them. All of `reproduce.py`, `modellab/rollup.py`, `modellab/chart.py` and `email_triage/prepare.py` did, as did most of this README and of the CI workflow.

## Run the email study on your own mailbox

You need a JSONL in the fixture schema (`tid,name,from,subject,snippet,date,labels,split,gold,prod`) plus a `tid<TAB>0|1` label file for the train rows. `pull.py` and `prepare.py` produce the JSONL from Gmail:

```bash
uv pip install -r requirements-pull.txt
GMAIL_TOKEN=token.json uv run python -m email_triage.pull RAW.jsonl 1500
uv run python -m email_triage.prepare RAW.jsonl DATA.jsonl --test-n 150 --prod-label "YOUR_FILTER_LABEL"
# hand-label the emails listed in DATA.test-tids.txt as GOLD.tsv (tid<TAB>0|1), then:
uv run python -m email_triage.prepare RAW.jsonl DATA.jsonl --test-n 150 --prod-label "YOUR_FILTER_LABEL" --gold GOLD.tsv
```

`prepare.py` splits by time (the newest `--test-n` emails are the test set) and sets `prod` from a label your existing filter applies. Then, with the pinned training stack:

```bash
uv pip install -r requirements-train.txt
uv run python -m email_triage.baseline DATA.jsonl LABELS.tsv OUT_DIR
uv run python -m email_triage.triage_binary lora DATA.jsonl LABELS.tsv OUT_DIR
uv run python -m email_triage.triage_binary zeroshot DATA.jsonl LABELS.tsv OUT_DIR
uv run python -m email_triage.make_results DATA.jsonl OUT_DIR results.json
uv run python -m email_triage.chart results.json chart.svg
```

## Development

```bash
uv run python reproduce.py --check  # what CI runs
uv run python -m pytest             # offline: no network, no model downloads
uv run ruff check .
uv run pre-commit run --all-files
uv run python -m modellab.rollup    # the model-comparison tables alone
```

`uv run` creates `.venv` from `uv.lock` on first use. `reproduce.py --check` fails if a recomputed number disagrees with its result file, a figure differs from what the code renders, or a table row or headline number is missing from this README. It is a text match, so a stale number left in some other sentence passes. CI runs it on Linux (Python 3.11 to 3.13) and Windows.

`reproduce.py` recomputes what can be derived from the result files (accuracy, precision, recall and F1 from the confusion counts, the paired differences, pass totals, cost per pass, grader spread, recorded spend, and in the "Other experiments" table the E06b mean accuracies and miss counts and the E07 caching savings) and reads the rest as stored (bootstrap intervals, McNemar p-values, latencies, training times, each grader's pass count per 12-run cell, including the majority-of-3 count, and the E06a and E01b scores). The E01-E05 and browser-tooling rows are not checked. Without uv: `python -m pip install -e . --group dev` (pip 25.1 or newer), then `python reproduce.py`.

## License

MIT, see [LICENSE](LICENSE).
