"""Power estimate for PLAN.md from the pilot runs, which use training-side sentences only.

Usage: python -m label_budget.pilot_power RUN_DIR

The pilot predicts the training-side sentences a draw left out, so the scored sentences differ a little from draw to
draw. Only sentences left out by every pilot draw are used. Variance parts come from those and are then scaled to the
size of the evaluation set and the planned number of draws.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from label_budget import stats
from label_budget.data import SPLIT, load
from label_budget.run import PLANS, draw_rows


def main(folder: str) -> None:
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    gold_all = [y for _, y in load("pool")]
    group = dict(zip(split["train"], split["train_groups"]))
    n, draws = PLANS["pilot"][0]
    left = []
    for d in range(draws):
        used = {group[r] for r in draw_rows("pilot", n, d, split["train"])}
        left.append([r for r in split["train"] if group[r] not in used])
    common = sorted(set.intersection(*map(set, left)))
    gold = np.array([gold_all[r] for r in common])
    preds = {}
    for s in ("lora", "embed", "tfidf"):
        preds[s] = []
        for d in range(draws):
            rec = json.loads((Path(folder) / f"pilot-{s}-n{n}-d{d}.json").read_text(encoding="utf-8"))
            at = dict(zip(left[d], stats.bits(rec["left_out"])))
            preds[s].append(np.array([at[r] for r in common]))
        print(s, "pilot accuracy per draw", [round(stats.accuracy(p, gold), 3) for p in preds[s]])
    rows = len(split["eval"])
    for other in ("tfidf", "embed"):
        diff = stats.paired_matrix(preds["lora"], preds[other], gold)
        c = stats.components(diff)
        print(f"\nLoRA minus {other}: {len(common)} sentences x {draws} draws, per-draw gaps "
              f"{[round(float(v), 3) for v in diff.mean(0)]}")
        print("variance parts", {k: round(v, 5) for k, v in c.items()})
        for sentences, k in ((rows, 10), (rows, 16), (split["eval_in_enron"].count("1"), 10)):
            se = stats.standard_error(c, sentences, k)
            p = {g: round(stats.power(g / 100, se, k, 0.025), 2) for g in (2, 3, 4, 5, 6)}
            print(f"  {sentences} sentences, {k} draws: standard error {100 * se:.2f} points, power by true gap {p}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
