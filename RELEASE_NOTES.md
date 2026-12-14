# Release notes

## v1.1.0

The first release after the audit of v1.0.0. No experiment was rerun. The result files were renamed and rewritten as plain records in the audit (commit `c532310`: numbers carried over, a few derived fields added, several free-text findings corrected); `results/email-triage/lora-triage.json` only gained a final newline. What changed is what the README claims, how it is checked, and how it reads.

**Results, restated**

- Email triage: the LoRA-tuned Qwen2.5-0.5B minus TF-IDF accuracy difference is now reported with its interval: +2.0 points (95% CI -4.8 to +8.8; McNemar p = 0.70). v1.0.0 gave only the p-value and called the two "statistically tied".
- A majority-class row (.527) shows the existing regex filter (.533) is a very low bar.
- The zero-shot row was scored with an earlier method and needs a rerun on private data. It is no longer in the main table or figure; its numbers and the reason are in a note.
- The model comparison is now a grader study: five LLM graders scored the same 72 kimi and deepseek answers, and the ranking flips with the grader (gemini-3.7-flash 35 vs 11, claude-sonnet-5.5 18 vs 32). The claim in `grader-robustness.json` that "kimi's apparent lead exists only under lenient graders" did not hold on that file's own rows; `results/README.md` records the correction.
- "What this does not show" lists the limits: LLM-made training labels never checked against the hand labels, hand-set hyperparameters with no validation split, one LoRA seed, LLM-only grading, kimi's output tokens falling from low to high effort.

**Checks**

- `reproduce.py` rebuilds the README tables from `results/`, recomputes the derivable numbers, redraws both figures and runs a fixture demo. `--check` fails if a number or figure differs or a table row or headline number is missing from the README (a text match).
- Tests make `--check` fail on a changed README number, figure and result file.
- CI on Ubuntu (Python 3.11 to 3.13) and Windows runs ruff, pytest and the check; a second job runs pre-commit and resolves the training and Gmail pins. Dev dependencies are locked in `uv.lock`.

**Reading it**

- The first screen gives what the repo is, the email result with its interval, the figure and one command.
- Both figures were redrawn to stand alone: the email figure marks the LoRA minus TF-IDF difference and shows training time and latency under each system; the grader figure sorts graders by kimi minus deepseek and writes the gap on each row.
- A "How it works" section with a diagram and a file map.

**Not in this release**

- The zero-shot rerun and any human check of the LLM graders: both need data that is not in this repo.

Commits written with an AI coding assistant carry a `Co-Authored-By: Claude` trailer.
