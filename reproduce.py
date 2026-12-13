"""Check every headline number in the README against the committed result files, and recompute those that can
be derived from them. Offline, a few seconds, no API keys.

Usage: python reproduce.py [--check]

Recomputed: accuracy, precision, recall and F1 (from the confusion counts), the paired accuracy differences,
pass totals, cost per pass, grader spread and recorded spend. Read as stored and only checked as text in the
README: bootstrap intervals, McNemar p-values, latencies, training times and per-cell pass counts (including
the majority-of-3 counts).

1. Email triage: recomputes accuracy, precision, recall and F1 from the confusion counts in
   results/email-triage/lora-triage.json and prints them with the stored intervals and McNemar p-values.
   The per-email predictions are private, so the paired accuracy difference is derived: the stored accuracies
   and exact McNemar p-value admit exactly one split of discordant emails, and the difference and its 95%
   interval follow from that split (email_triage.metrics.acc_diff_ci).
2. Model comparison: the effort-ladder table and the per-grader table (modellab.rollup).
3. Figures: renders docs/email-triage.svg and docs/grader-passes.svg.
4. Fixture demo: runs the TF-IDF baseline and the results assembly on 20 synthetic emails
   (tests/fixtures; needs scikit-learn from the dev group).

With --check it exits non-zero if a recomputed number disagrees with the results file, a figure differs
from the committed one, or a headline line is missing from README.md. The README check is a substring match:
it catches a missing number, not a contradicting stale number elsewhere in the text. CI runs it that way.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

from email_triage import chart as email_chart
from email_triage.metrics import acc_diff_ci, mcnemar_exact_p, prf
from modellab import chart as grader_chart
from modellab import rollup

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
EMAIL = RESULTS / "email-triage" / "lora-triage.json"
NAMES = {"production-rules": "Regex rules (existing filter)", "zeroshot": "Zero-shot Qwen2.5-1.5B-Instruct",
         "tfidf": "TF-IDF + logistic regression", "lora": "LoRA-tuned Qwen2.5-0.5B"}


def f3(x: float) -> str:
    """0.7 -> '.700' (the README's three-decimal style)."""
    return f"{x:.3f}".removeprefix("0")


def preds_from_counts(m: dict) -> list[dict]:
    return ([{"gold": 1, "pred": 1, "ms": 0}] * m["tp"] + [{"gold": 0, "pred": 1, "ms": 0}] * m["fp"]
            + [{"gold": 1, "pred": 0, "ms": 0}] * m["fn"] + [{"gold": 0, "pred": 0, "ms": 0}] * m["tn"])


def discordant_splits(right_a: int, right_b: int, n: int, p: float) -> list[tuple[int, int]]:
    """Every (a right & b wrong, a wrong & b right) split consistent with both correct counts and the stored p."""
    d = right_a - right_b
    out = []
    for b10 in range(n + 1):
        b01 = b10 + d
        if 0 <= b01 <= min(right_a, n - right_b) and b10 <= min(right_b, n - right_a) and mcnemar_exact_p(b01, b10) == p:
            out.append((b01, b10))
    return out


def email_section() -> tuple[list[str], list[str], list[str]]:
    """(printed lines, disagreements with the results file, strings README.md must contain)."""
    d = json.loads(EMAIL.read_text(encoding="utf-8"))
    n, problems, must = d["test_n"], [], []
    lines = [f"Email triage, n = {n} held-out emails", "",
             "| System | Acc (95% CI) | Precision | Recall | F1 (95% CI) |", "|---|---|---|---|---|"]
    for key, name in NAMES.items():
        m = d["models"][key]
        r = prf(preds_from_counts(m))
        for k in ("acc", "precision", "recall", "f1"):
            if r[k] != m[k]:
                problems.append(f"{key}: {k} recomputed {r[k]} but the results file says {m[k]}")
        acc = f"{f3(r['acc'])} ({f3(m['acc_ci'][0])}-{f3(m['acc_ci'][1])})"
        f1 = f"{f3(r['f1'])} ({f3(m['f1_ci'][0])}-{f3(m['f1_ci'][1])})"
        lines.append(f"| {name} | {acc} | {f3(r['precision'])} | {f3(r['recall'])} | {f1} |")
        must += [acc, f1]
    for key in ("zeroshot", "tfidf", "lora"):  # latency and training time are read from the file, not recomputed
        m = d["models"][key]
        must.append(f"| {m['p50_ms']:g} / {m['p95_ms']:g} ms")
    must += [f"{d['models']['tfidf']['train_seconds']} s", f"{d['models']['lora']['train_seconds']} s"]
    rules = d["models"]["production-rules"]
    must.append(f"caught {rules['tp']} of {rules['tp'] + rules['fn']} important emails")
    pos = d["models"]["lora"]["tp"] + d["models"]["lora"]["fn"]
    lines += ["", f"Majority class (always 'skip'): {f3((n - pos) / n)}", ""]
    right = {k: m["tp"] + m["tn"] for k, m in d["models"].items()}
    for other in ("tfidf", "production-rules", "zeroshot"):
        p = d["mcnemar_p_vs_lora"][other]
        splits = discordant_splits(right["lora"], right[other], n, p)
        if len(splits) != 1:
            lines.append(f"LoRA vs {other}: McNemar p = {p} (stored); {len(splits)} discordant splits fit it, "
                         "so the paired difference is not derivable")
            continue
        b01, b10 = splits[0]
        diff, (lo, hi) = acc_diff_ci(b01, b10, n)
        lines.append(f"LoRA vs {other}: {b01} emails only LoRA got right, {b10} only {other}; McNemar p = {p}; "
                     f"accuracy difference {diff * 100:+.1f} points (95% CI {lo * 100:+.1f} to {hi * 100:+.1f})")
        must.append(f"| {b01} | {b10} | {diff * 100:+.1f} points ({lo * 100:+.1f} to {hi * 100:+.1f}) |")
        if other == "tfidf":
            must.append(f"{diff * 100:+.1f} points (95% CI {lo * 100:+.1f} to {hi * 100:+.1f}")
            must.append(f"p = {p:.2f}")
    return lines, problems, must


def model_section() -> tuple[list[str], list[str]]:
    ladder = rollup.effort_ladder(str(RESULTS))
    spread = rollup.grader_spread(str(RESULTS))
    graders = rollup.by_grader(str(RESULTS))
    names = json.loads((RESULTS / "grader-robustness.json").read_text(encoding="utf-8"))["graders"]
    usd = rollup._usd
    lines = [f"Effort ladder: {sum(v['runs'] for v in ladder.values())} runs", "",
             "| Model | Passed, luna | $/pass, luna | Passed, majority of 3 | $/pass, majority | Grader spread per cell |",
             "|---|---|---|---|---|---|"]
    for m, v in ladder.items():
        flag = " (contaminated)" if v["majority_conflicting_graders"] else ""
        lo, hi = spread[m]["spread_common"]
        lines.append(f"| {v['model'].split('/')[-1]} | {v['passed_luna']}/{v['runs']} | {usd(v['cost_per_pass_luna'])} | "
                     f"{v['passed_majority']}/{v['runs']}{flag} | {usd(v['cost_per_pass_majority'])} | {lo}-{hi} of 12 |")
    lines += ["", "| Grader | " + " | ".join(v["model"].split("/")[-1] for v in ladder.values()) + " |",
              "|---" * (len(ladder) + 1) + "|"]
    for g, per in graders.items():
        cells = []
        for m in ladder:
            v = per.get(m)
            cells.append("not graded" if v is None else
                         f"{v['passed']}/{v['runs']}{' (same family)' if v['same_family'] else ''}, "
                         f"{usd(v['cost_per_pass'])}")
        lines.append(f"| {names[g].split('/')[-1]} | " + " | ".join(cells) + " |")
    must = [ln for ln in lines if ln.startswith("| ") and not ln.startswith(("| Model", "| Grader"))]
    ladder_file = json.loads((RESULTS / "e08b-effort-ladder.json").read_text(encoding="utf-8"))
    kimi_out = ladder_file["mean_output_tokens_per_run"]["kimi-k2.6"]
    must.append(f"kimi, mean output tokens fell from {kimi_out['low']:,} at low to {kimi_out['high']:,} at high")
    knob = json.loads((RESULTS / "e08a-reasoning-knob.json").read_text(encoding="utf-8"))["output_tokens_by_level"]
    must.append(f"Mean output rose from {round(sum(knob['low']) / 2)} tokens at low to {round(sum(knob['high']) / 2)} "
                f"at high; the two medium runs were {knob['medium'][0]} and {knob['medium'][1]}")
    per_level = ladder_file["pass_counts_out_of_12_runs_per_level"]
    must.append(", ".join(f"{rollup._short(k)} " + "/".join(str(v[lv]) for lv in rollup.LEVELS)
                          for k, v in per_level.items()))
    spend = f"${rollup.recorded_spend(str(RESULTS)):.2f}"
    must.append(f"Recorded spend across all result files is {spend}")
    lines += ["", f"Recorded spend across result files: {spend}"]
    return lines, must


def figures(out_dir: Path) -> list[str]:
    problems = []
    email_chart.main(str(EMAIL), str(out_dir / "email-triage.svg"))
    grader_chart.main(str(RESULTS), str(out_dir / "grader-passes.svg"))
    for name in ("email-triage.svg", "grader-passes.svg"):
        if (out_dir / name).read_bytes() != (ROOT / "docs" / name).read_bytes().replace(b"\r\n", b"\n"):
            problems.append(f"docs/{name} differs from what the code renders from results/")
    return problems


def fixture_demo(out_dir: Path) -> list[str]:
    from email_triage import baseline, make_results

    fx = ROOT / "tests" / "fixtures"
    baseline.run(str(fx / "emails_synth.jsonl"), str(fx / "train_labels_synth.tsv"), str(out_dir))
    res = make_results.main(str(fx / "emails_synth.jsonl"), str(out_dir), str(out_dir / "results.json"))
    return [] if res["test_n"] == 10 and "tfidf" in res["models"] else ["fixture demo did not produce a tfidf row"]


def main(argv: list[str]) -> int:
    check = "--check" in argv
    email_lines, problems, must = email_section()
    model_lines, model_must = model_section()
    print("\n".join(email_lines + [""] + model_lines))
    with tempfile.TemporaryDirectory() as tmp:
        problems += figures(Path(tmp))
        print("\nFigures re-rendered from results/:", "identical to docs/" if not problems else "DIFFERENT")
        print("\nFixture demo (20 synthetic emails, TF-IDF baseline):")
        problems += fixture_demo(Path(tmp))
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    missing = [s for s in must + model_must if s not in readme]
    problems += [f"README.md is missing: {s}" for s in missing]
    print("\nREADME headline numbers:", "all present" if not missing else f"{len(missing)} missing")
    for p in problems:
        print("PROBLEM:", p)
    if not problems:
        print("\nAll README numbers match the committed files.")
    return 1 if (check and problems) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
