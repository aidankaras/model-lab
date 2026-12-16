"""Public data for the label-budget study: download by hash, read, and split by group.

Usage:
  python -m label_budget.data download            fetch the two text files into data/label-budget/ (git-ignored)
  python -m label_budget.data split [MATCH.json]  rebuild results/label-budget/split.json (needs scikit-learn)
  python -m label_budget.data shared MATCH.json   list the rows that share a message with the other side all the same

The text stays out of this repository because it names real people. Committed files refer to a sentence by its
row number in the original file. MATCH.json is written by label_budget.match_enron (sentence -> archive messages).
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "label-budget"
SPLIT = ROOT / "results" / "label-budget" / "split.json"
BASE = "https://raw.githubusercontent.com/ParakweetLabs/EmailIntentDataSet/master/src/resources/"
FILES = {  # local name: (remote name, sha256)
    "pool": ("Ask0729-fixed.txt", "1dafc1b367cf2fb1e8b4a944b67e14578bcb1085f2f02ea150be45c373fbe8cd"),
    "public-test": ("testSet-qualifiedBatch-fixed.txt",
                    "1b5ebc45a80c1e7fdeed656b7db7cec8e50eb18f562daa20070f1e3187e01e4a"),
}
NEAR = 0.6  # character 4-5-gram cosine above this links two sentences
TRAIN_ROWS = 1200  # rows kept for training draws; every other clean row is evaluated
SPLIT_SEED = 20261215
SUBJECT_KEY = 8  # subjects with fewer letters or digits than this ("fyi", "lunch") do not link messages
MAX_COPIES = 10  # a sentence found in more archive files than this is boilerplate and does not link messages


def path(name: str) -> Path:
    return DATA / f"{name}.txt"


def download() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    for name, (remote, want) in FILES.items():
        blob = urllib.request.urlopen(BASE + remote, timeout=60).read()
        got = hashlib.sha256(blob).hexdigest()
        if got != want:
            raise SystemExit(f"{remote}: sha256 is {got}, expected {want}")
        path(name).write_bytes(blob)
        print(f"{path(name)}: {len(blob)} bytes, hash ok")


def load(name: str) -> list[tuple[str, int]]:
    """(sentence, label) rows in file order; label 1 = the sentence asks or proposes something."""
    if not path(name).exists():
        raise SystemExit("data missing: run `python -m label_budget.data download` first")
    blob = path(name).read_bytes()
    if hashlib.sha256(blob).hexdigest() != FILES[name][1]:
        raise SystemExit(f"{path(name)} does not match its pinned hash")
    rows = []
    for line in blob.decode("utf-8", errors="replace").split("\n"):
        label, _, text = line.rstrip("\r").partition("\t")
        if label in ("Yes", "No") and text.strip():
            rows.append((text.strip(), int(label == "Yes")))
    return rows


def groups(n: int, links: list[tuple[int, int]]) -> list[int]:
    """Connected components: rows joined by any chain of links share a group id (the smallest row in it)."""
    parent = list(range(n))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in links:
        a, b = root(i), root(j)
        parent[max(a, b)] = min(a, b)
    return [root(i) for i in range(n)]


def near_links(texts: list[str], others: list[str]) -> tuple[list[tuple[int, int]], set[int]]:
    """(near-duplicate pairs inside texts, rows of texts that nearly duplicate a row of others)."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    x = TfidfVectorizer(analyzer="char_wb", ngram_range=(4, 5), sublinear_tf=True).fit_transform(texts + others)
    a, b = x[:len(texts)], x[len(texts):]
    inside = (a @ a.T).tocoo()
    cross = (a @ b.T).tocoo()
    pairs = [(int(i), int(j)) for i, j, v in zip(inside.row, inside.col, inside.data) if i < j and v > NEAR]
    return sorted(pairs), {int(i) for i, v in zip(cross.row, cross.data) if v > NEAR}


def assign(group_of: dict[int, int], train_rows: int, seed: int) -> tuple[list[int], list[int]]:
    """Whole groups go to training in a seeded random order until it holds train_rows rows; the rest are evaluated."""
    members: dict[int, list[int]] = {}
    for row, g in sorted(group_of.items()):
        members.setdefault(g, []).append(row)
    order = sorted(members)
    random.Random(seed).shuffle(order)
    train: list[int] = []
    for g in order:
        if len(train) + len(members[g]) <= train_rows:
            train += members[g]
    chosen = set(train)
    return sorted(train), [r for r in sorted(group_of) if r not in chosen]


def build_split(match_path: str | None) -> dict:
    rows, test = load("pool"), load("public-test")
    pairs, near_test = near_links([t for t, _ in rows], [t for t, _ in test])
    links, matched = list(pairs), set()
    if match_path:
        hits = json.loads(Path(match_path).read_text())["hits"]
        first: dict[str, int] = {}
        for key, found in sorted(hits.items()):
            name, row = key.split(":")
            if name != "train":
                continue
            i = int(row)
            matched.add(i)
            if len(found) > MAX_COPIES:
                continue
            for msg, subject in found:
                for k in (f"m:{msg}", f"s:{subject}" if len(subject) >= SUBJECT_KEY else None):
                    if k:
                        links.append((first.setdefault(k, i), i))
    g = groups(len(rows), links)
    keep = {i: g[i] for i in range(len(rows)) if i not in near_test}
    train, evaluation = assign(keep, TRAIN_ROWS, SPLIT_SEED)
    return {
        "source": "ParakweetLabs/EmailIntentDataSet, Ask0729-fixed.txt (pool) and testSet-qualifiedBatch-fixed.txt",
        "sha256": {k: v[1] for k, v in FILES.items()},
        "rule": f"near duplicates (cosine > {NEAR}) and sentences from one Enron message or subject stay on one side; "
                f"pool rows that nearly duplicate a public test row are dropped; split seed {SPLIT_SEED}",
        "pool_rows": len(rows), "dropped_near_public_test": sorted(near_test),
        "train": train, "eval": evaluation,
        "eval_labels": "".join(str(rows[i][1]) for i in evaluation),
        "eval_groups": [g[i] for i in evaluation],
        "eval_in_enron": "".join(str(int(i in matched)) for i in evaluation),
        "train_groups": [g[i] for i in train],
        "public_test_labels": "".join(str(y) for _, y in test),
    }


def shared_rows(split: dict, hits: dict[str, list]) -> dict:
    """Rows found in too many archive files to be linked, and rows with a message in common across the split."""
    side = {r: "train" for r in split["train"]} | {r: "eval" for r in split["eval"]}
    files = {int(k.split(":")[1]): {m for m, _ in v} for k, v in hits.items() if k.startswith("train:")}
    files = {r: f for r, f in files.items() if r in side}
    seen: dict[str, set[str]] = {}
    for r, f in files.items():
        for m in f:
            seen.setdefault(m, set()).add(side[r])
    both = sorted(r for r, f in files.items() if any(len(seen[m]) == 2 for m in f))
    short = {r: {s for _, s in hits[f"train:{r}"] if 0 < len(s) < SUBJECT_KEY}
             for r, f in files.items() if len(f) <= MAX_COPIES}
    short = {r: subjects for r, subjects in short.items() if subjects}
    used: dict[str, set[str]] = {}
    for r, subjects in short.items():
        for s in subjects:
            used.setdefault(s, set()).add(side[r])
    return {
        "what": f"Pool rows. not_linked: found in more than {MAX_COPIES} archive files, so the split did not link their "
                "messages. shared_*: rows with an archive message in common with a row on the other side. short_subject: "
                f"other rows with a non-empty subject under {SUBJECT_KEY} letters or digits, which does not link either. "
                "short_subject_shared: those whose short subject also occurs on the other side.",
        "not_linked": sorted(r for r, f in files.items() if len(f) > MAX_COPIES),
        "shared_train": [r for r in both if side[r] == "train"], "shared_eval": [r for r in both if side[r] == "eval"],
        "short_subject": sorted(short),
        "short_subject_shared": sorted(r for r, subjects in short.items() if any(len(used[s]) == 2 for s in subjects)),
    }


def compact(d: dict) -> str:
    """JSON with one key per line, so diffs stay readable and long id lists stay short."""
    return "{\n" + ",\n".join(f"  {json.dumps(k)}: {json.dumps(v)}" for k, v in d.items()) + "\n}\n"


def main(argv: list[str]) -> None:
    if argv[:1] == ["download"]:
        download()
    elif argv[:1] == ["split"]:
        d = build_split(argv[1] if len(argv) > 1 else None)
        SPLIT.parent.mkdir(parents=True, exist_ok=True)
        SPLIT.write_text(compact(d), encoding="utf-8", newline="\n")
        sizes: dict[int, int] = {}
        for x in d["eval_groups"] + d["train_groups"]:
            sizes[x] = sizes.get(x, 0) + 1
        print(f"train {len(d['train'])}, eval {len(d['eval'])}, eval positive {d['eval_labels'].count('1')}, "
              f"eval found in Enron {d['eval_in_enron'].count('1')}, dropped {len(d['dropped_near_public_test'])}, "
              f"groups {len(sizes)}, largest {max(sizes.values())}")
    elif argv[:1] == ["shared"] and len(argv) == 2:
        d = shared_rows(json.loads(SPLIT.read_text(encoding="utf-8")), json.loads(Path(argv[1]).read_text())["hits"])
        SPLIT.with_name("shared-rows.json").write_text(compact(d), encoding="utf-8", newline="\n")
        print({k: len(v) for k, v in d.items() if k != "what"})
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
