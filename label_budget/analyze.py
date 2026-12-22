"""Rebuild every number of the label-budget study from the committed predictions. Offline, needs numpy, no text.

Usage:
  python -m label_budget.analyze                 recompute and write results/label-budget/summary.json
  python -m label_budget.analyze collect DIR     gather finished points from a run folder into runs.jsonl

Before anything is computed, validate() checks that the split has no overlap, that every planned run is there exactly
once, that every prediction string covers the whole evaluation set, and that the recorded choice follows the rule.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from label_budget import stats
from label_budget.systems import SETTINGS, pick

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "label-budget"
SYSTEMS = ("lora", "embed", "tfidf")
NAMES = {"lora": "LoRA fine-tune", "embed": "Embeddings + logistic regression", "tfidf": "TF-IDF + logistic regression"}
PRIMARY_N, GAP, LEVEL = 256, 0.04, 0.975  # PLAN.md: primary size, smallest gap that matters, two comparisons at 97.5%
DRAWS = {64: 5, 128: 5, 256: 10, 512: 3}
SECOND_LOOK_MIN = 600


def read(res: Path = RES) -> tuple[dict, list[dict], dict]:
    split = json.loads((res / "split.json").read_text(encoding="utf-8"))
    runs = [json.loads(line) for line in (res / "runs.jsonl").read_text(encoding="utf-8").splitlines() if line]
    slices = json.loads((res / "slices.json").read_text(encoding="utf-8"))
    return split, runs, slices


def validate(split: dict, runs: list[dict], slices: dict) -> list[str]:
    """Problems that would make the numbers meaningless. Empty list = fine."""
    bad = []
    train, ev, dropped = set(split["train"]), set(split["eval"]), set(split["dropped_near_public_test"])
    n_eval, n_test = len(split["eval"]), len(split["public_test_labels"])
    if train & ev or dropped & (train | ev):
        bad.append("a row is on both sides of the split")
    if set(split["train_groups"]) & set(split["eval_groups"]):
        bad.append("a group of near duplicates or one message is on both sides of the split")
    if len(train) + len(ev) + len(dropped) != split["pool_rows"] or len(ev) != n_eval or len(train) != len(split["train"]):
        bad.append("split rows do not add up to the pool")
    for key in ("eval_labels", "eval_groups", "eval_in_enron"):
        if len(split[key]) != n_eval:
            bad.append(f"{key} does not cover the evaluation set")
    for name, s in slices["slices"].items():
        if len(s) != n_eval:
            bad.append(f"slice {name} does not cover the evaluation set")
    want = sorted((s, n, d) for s in SYSTEMS for n, k in DRAWS.items() for d in range(k))
    if sorted((r["system"], r["n"], r["draw"]) for r in runs) != want:
        bad.append("runs.jsonl does not hold every planned run exactly once")
    for r in runs:
        tag = f"{r['system']} n={r['n']} draw={r['draw']}"
        if len(r["eval"]) != n_eval or len(r["public_test"]) != n_test or set(r["eval"] + r["public_test"]) - {"0", "1"}:
            bad.append(f"{tag}: predictions do not cover the evaluation set")
        listed = [list(s) for s in SETTINGS[r["system"]]]
        if [t["setting"] for t in r["tuning"]] != listed or r["chosen"] != r["tuning"][pick(r["tuning"])]["setting"]:
            bad.append(f"{tag}: the chosen setting does not follow the rule")
    return bad


def verdict(lo: float, hi: float) -> str:
    """PLAN.md's reading of an interval for LoRA minus the other system."""
    if lo > 0:
        return "better, by a gap that matters" if lo >= GAP else "better, size open"
    if hi < 0:
        return "worse"
    return "no gain that matters" if hi < GAP else "undecided"


def compare(preds: dict, n: int, other: str, gold: np.ndarray, groups: list[int], keep: np.ndarray,
            system: str = "lora") -> dict:
    """system minus other, unrounded: pages round once, when a number is printed."""
    a = [p[keep] for p in preds[system, n]]
    b = [p[keep] for p in preds[other, n]]
    diff = stats.paired_matrix(a, b, gold[keep])
    mean, lo, hi = stats.two_way_bootstrap(diff, [g for g, k in zip(groups, keep) if k], LEVEL)
    return {"diff": mean, "low": lo, "high": hi, "verdict": verdict(lo, hi),
            f"only_{system}_right": float((diff == 1).sum(0).mean()),
            "only_other_right": float((diff == -1).sum(0).mean())}


def level_row(preds: list[np.ndarray], gold: np.ndarray, keep: np.ndarray) -> dict:
    acc = [stats.accuracy(p[keep], gold[keep]) for p in preds]
    f = [stats.f1(p[keep], gold[keep]) for p in preds]
    return {"acc": float(np.mean(acc)), "acc_min": min(acc), "acc_max": max(acc), "f1": float(np.mean(f))}


def majority(gold: np.ndarray) -> float:
    return max(float(gold.mean()), 1 - float(gold.mean()))


def summarize(split: dict, runs: list[dict], slices: dict) -> dict:
    gold, groups = stats.bits(split["eval_labels"]), split["eval_groups"]
    test_gold = stats.bits(split["public_test_labels"])
    runs = sorted(runs, key=lambda r: (r["system"], r["n"], r["draw"]))
    preds: dict = {}
    test: dict = {}
    for r in runs:
        preds.setdefault((r["system"], r["n"]), []).append(stats.bits(r["eval"]))
        test.setdefault((r["system"], r["n"]), []).append(stats.bits(r["public_test"]))
    every = np.ones(len(gold), dtype=bool)
    enron = stats.bits(split["eval_in_enron"]).astype(bool)
    out: dict = {"eval_rows": len(gold), "eval_majority": majority(gold), "primary_n": PRIMARY_N,
                 "gap_that_matters": GAP, "interval_level": LEVEL}
    out["levels"] = {str(n): {s: level_row(preds[s, n], gold, every) for s in SYSTEMS} for n in DRAWS}
    out["primary"] = {o: compare(preds, PRIMARY_N, o, gold, groups, every) for o in ("tfidf", "embed")}
    e = compare(preds, PRIMARY_N, "tfidf", gold, groups, every, system="embed")  # not in the plan, so no verdict
    out["embed_minus_tfidf_exploratory"] = {k: e[k] for k in ("diff", "low", "high")}
    out["other_sizes_exploratory"] = {
        str(n): {o: compare(preds, n, o, gold, groups, every) for o in ("tfidf", "embed")} for n in DRAWS if n != PRIMARY_N}
    if int(enron.sum()) >= SECOND_LOOK_MIN:
        out["enron_second_look"] = {
            "rows": int(enron.sum()), "majority": majority(gold[enron]),
            "levels": {s: level_row(preds[s, PRIMARY_N], gold, enron) for s in SYSTEMS},
            **{o: compare(preds, PRIMARY_N, o, gold, groups, enron) for o in ("tfidf", "embed")}}
    else:
        out["enron_second_look"] = {"rows": int(enron.sum()), "skipped": f"fewer than {SECOND_LOOK_MIN} rows"}
    shared = json.loads((RES / "shared-rows.json").read_text(encoding="utf-8"))
    apart = np.array([r not in set(shared["shared_eval"]) for r in split["eval"]])
    out["without_shared_messages_after_scoring"] = {
        "rows": int(apart.sum()), **{o: compare(preds, PRIMARY_N, o, gold, groups, apart) for o in ("tfidf", "embed")}}
    t_every = np.ones(len(test_gold), dtype=bool)
    out["public_test_exploratory"] = {
        "rows": len(test_gold), "majority": majority(test_gold),
        "levels": {s: level_row(test[s, PRIMARY_N], test_gold, t_every) for s in SYSTEMS},
        **{o: compare(test, PRIMARY_N, o, test_gold, list(range(len(test_gold))), t_every) for o in ("tfidf", "embed")}}
    out["slices_exploratory"] = {}
    for name, marks in slices["slices"].items():
        for value, label in enumerate(slices["values"][name]):
            keep = np.array([c == str(value) for c in marks])
            row = {s: level_row(preds[s, PRIMARY_N], gold, keep)["acc"] for s in SYSTEMS}
            out["slices_exploratory"][f"{name}: {label}"] = {
                "rows": int(keep.sum()), "labeled_1": float(gold[keep].mean()), **row,
                **{f"minus_{o}": {k: c[k] for k in ("diff", "low", "high")}
                   for o in ("tfidf", "embed") for c in [compare(preds, PRIMARY_N, o, gold, groups, keep)]}}
    wrong = np.stack([np.stack(preds[s, PRIMARY_N]) != gold for s in SYSTEMS]).mean(1)  # systems x sentences
    out["all_systems_mostly_wrong"] = int((wrong > 0.5).all(0).sum())
    seconds = {"tune_s": lambda r: r["tune_s"], "fit_s": lambda r: r["fit_s"], "total_s": lambda r: r["tune_s"] + r["fit_s"]}
    out["time_s"] = {s: {str(n): {k: float(np.median([f(r) for r in runs if (r["system"], r["n"]) == (s, n)]))
                                  for k, f in seconds.items()} for n in DRAWS} for s in SYSTEMS}
    return out


def collect(folder: str) -> None:
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(folder).glob("main-*.json"))]
    runs.sort(key=lambda r: (r["n"], SYSTEMS.index(r["system"]), r["draw"]))
    (RES / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in runs), encoding="utf-8", newline="\n")
    pilot = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(folder).glob("pilot-*.json"))]
    if pilot:  # training-side record behind the power estimate in PLAN.md
        (RES / "pilot.jsonl").write_text("".join(json.dumps(r) + "\n" for r in pilot), encoding="utf-8", newline="\n")
    print(len(runs), "runs written to runs.jsonl,", len(pilot), "to pilot.jsonl")


def ten_decimals(x):
    """Enough digits to lose nothing on a page, few enough to be the same on every platform."""
    if isinstance(x, dict):
        return {k: ten_decimals(v) for k, v in x.items()}
    return round(x, 10) if isinstance(x, float) else x


def render(summary: dict) -> str:
    return json.dumps(ten_decimals(summary), indent=1) + "\n"


def main(argv: list[str]) -> int:
    if argv[:1] == ["collect"]:
        collect(argv[1])
        return 0
    split, runs, slices = read()
    problems = validate(split, runs, slices)
    if problems:
        print("\n".join(problems))
        return 1
    s = summarize(split, runs, slices)
    (RES / "summary.json").write_text(render(s), encoding="utf-8", newline="\n")
    print(json.dumps({k: s[k] for k in ("primary", "enron_second_look", "other_sizes_exploratory")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
