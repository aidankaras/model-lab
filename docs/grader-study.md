# The grader study: the winner changed with the grader

A separate, earlier study. Five LLM graders scored the same 72 answers from two models. gemini-3.7-flash passed 35 of 36 for kimi-k2.6 and 11 of 36 for deepseek-v4.1-flash. claude-sonnet-5.5 passed 18 and 32. Neither grader shares a family with either model. There are no human grades, so the study can't say which grader is closer to right.

![Passes out of 36 for kimi-k2.6, deepseek-v4.1-flash and glm-5.3-flash under five LLM graders, rows sorted by kimi minus deepseek, from kimi ahead by 24 under gemini-3.7-flash to deepseek ahead by 14 under claude-sonnet-5.5](grader-passes.svg)

**What to take from it.** A model comparison graded by one LLM can say more about the grader than about the models.

**What it can't show.** Which model is better. There are 6 tasks with 2 runs each at 3 effort levels, the prompts, answers and single verdicts are private, and the runs happened in a harness that is not in this repository. The counts can be added up again from the committed files; the study can't be rerun.

## Setup

Three low-cost models answered 6 planning tasks (plan, delegation brief, debug triage, cost judgment, 3-way choice, verify before reporting) at 3 reasoning-effort levels, 2 runs each: 108 answers, one-shot, no tools. An answer passes or fails, and an invented fact is an automatic fail. Cost per pass is what the model's answers cost divided by the answers that passed; grader cost is left out.

## Every grader

Passes out of 36 and cost per pass:

| Grader | kimi-k2.6 | deepseek-v4.1-flash | glm-5.3-flash |
|---|---|---|---|
| gpt-6-luna | 17/36, $0.0129 | 14/36, $0.0015 | 17/36, $0.0009 |
| gemini-3.7-flash | 35/36, $0.0063 | 11/36, $0.0019 | 16/36, $0.0010 |
| deepseek-v4-pro | 29/36, $0.0075 | 29/36 (same family), $0.0007 | 26/36, $0.0006 |
| claude-sonnet-5.5 | 18/36, $0.0122 | 32/36, $0.0007 | not graded |
| step-5-preview | 34/36, $0.0064 | 35/36, $0.0006 | not graded |

A majority of three graders does not settle it. Two of the three pass kimi far more often than luna does, so the majority does too:

| Model | Passed, luna | $/pass, luna | Passed, majority of 3 | $/pass, majority | Grader spread per cell |
|---|---|---|---|---|---|
| kimi-k2.6 | 17/36 | $0.0129 | 29/36 | $0.0075 | 5-7 of 12 |
| deepseek-v4.1-flash | 14/36 | $0.0015 | 16/36 (contaminated) | $0.0013 | 6-7 of 12 |
| glm-5.3-flash | 17/36 | $0.0009 | 17/36 | $0.0009 | 2-4 of 12 |

The spread is the largest minus the smallest pass count among luna, gemini-3.7-flash and deepseek-v4-pro on each 12-answer cell. "Contaminated": deepseek-v4-pro is from the same family as the deepseek model it graded.

## Limits

- Costs order the models more steadily than passes do: kimi costs the most per pass under all five graders, and glm the least under the three that graded it.
- Effort did not move pass counts consistently (low/medium/high out of 12 under luna: kimi 5/5/7, deepseek 4/7/3, glm 7/5/5). For kimi, mean output tokens fell from 1,079 at low to 943 at high, so the setting may not have reached it.
- Input tokens per answer differ by model on identical tasks (about 4.2k for kimi, 7.4k for deepseek, 11.9k for glm), and the files do not say why.
- The debug-triage task failed in every cell under luna, so luna could pass at most 30 of 36 per model. Grader verdicts were read from text output by an approximate parser.
- Names and prices are as recorded at run time through an OpenAI-compatible router.

## Smaller trials from the same setup

One to twenty prompts each, mostly one grader or rater. They are kept as records.

| Trial | Finding | File |
|---|---|---|
| Reasoning-effort setting (kimi, 1 prompt, 2 runs per level) | Mean output rose from 474 tokens at low to 930 at high; the two medium runs were 286 and 991. | [`e08a`](../results/e08a-reasoning-knob.json) |
| Goal to worker role (12 goals, 3 models) | gpt-6-luna 12/12, glm-5.3-flash 12/12, deepseek-v4-flash 11/12. | [`e06a`](../results/e06a-goal-routing.json) |
| Route decision (20 scenarios, 2 models, 2 runs each) | Mean accuracy gpt-6-luna 0.675, deepseek-v4-flash 0.650. 19 of the 27 misses are on five items labeled "none" where both models answered "default". | [`e06b`](../results/e06b-scenario-routing.json) |
| Tasks from real sessions, no tools (10 tasks) | glm 10/10, deepseek 10/10, kimi 7/10. A pass mostly means the answer did not invent specifics. | [`e01b`](../results/e01b-session-benchmark.json) |
| Prompt caching (two 7-turn sessions on glm) | Caching saved only 21% and 35% of input cost, because cached input on glm is only about 1.6x cheaper than fresh input (6.7x on deepseek, not run). | [`e07`](../results/e07-prompt-cache.json) |
| Quick studies, browser tooling | Described in the index. | [`results/README.md`](../results/README.md) |

Recorded spend across all result files is $0.61; some grader passes have no recorded cost. `python -m modellab.rollup` adds up the tables above, and `reproduce.py --check` compares them with this page.
