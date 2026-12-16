"""Mark every evaluation sentence with the slices named in PLAN.md. Writes codes only, no text.

Usage: python -m label_budget.slices      (needs the downloaded data; writes results/label-budget/slices.json)
"""
from __future__ import annotations

import json
import re
import statistics

from label_budget.data import SPLIT, compact, load

CUE = re.compile(r"\b(please|pls|let me know|let us know|let'?s|(can|could|would|will) (you|u|we))\b", re.I)
VALUES = {
    "length": ["up to 8 words", "9 to 20 words", "more than 20 words"],
    "question mark": ["no", "yes"],
    "request cue": ["no", "yes"],
    "found in Enron": ["no", "yes"],
    "words seen on the training side": ["below the median", "at or above the median"],
}


def words(t: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", t.lower())


def length_code(t: str) -> int:
    n = len(t.split())
    return 0 if n <= 8 else 1 if n <= 20 else 2


def mark(texts: list[str], train_texts: list[str], in_enron: str) -> dict[str, str]:
    vocab = {w for t in train_texts for w in words(t)}
    share = [sum(w in vocab for w in words(t)) / max(1, len(words(t))) for t in texts]
    mid = statistics.median(share)
    codes = {
        "length": [length_code(t) for t in texts],
        "question mark": [int("?" in t) for t in texts],
        "request cue": [int(bool(CUE.search(t))) for t in texts],
        "found in Enron": [int(c) for c in in_enron],
        "words seen on the training side": [int(s >= mid) for s in share],
    }
    return {k: "".join(map(str, v)) for k, v in codes.items()}


def main() -> None:
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    pool = [t for t, _ in load("pool")]
    marks = mark([pool[i] for i in split["eval"]], [pool[i] for i in split["train"]], split["eval_in_enron"])
    out = SPLIT.with_name("slices.json")
    out.write_text(compact({"values": VALUES, "slices": marks}), encoding="utf-8", newline="\n")
    for k, v in marks.items():
        print(k, {name: v.count(str(i)) for i, name in enumerate(VALUES[k])})


if __name__ == "__main__":
    main()
