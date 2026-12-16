"""Find which messages of the CMU Enron archive contain each sentence of the pool and the public test file.

Usage: python -m label_budget.match_enron enron_mail_20150507.tar.gz MATCH.json

The archive is streamed and never unpacked. MATCH.json holds archive paths and subject keys, so it stays out of the
repository; the split keeps only a 0/1 flag per row. Letters and digits are compared, lower-cased, so line wraps and
punctuation do not matter. Sentences with fewer than 24 such characters are too generic to search and stay unmatched.
"""
from __future__ import annotations

import json
import re
import sys
import tarfile
import time

from label_budget.data import load

KEY = 24
CAP = 50  # archive copies stored per sentence


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def subject_key(head: str) -> str:
    m = re.search(r"^Subject:(.*)$", head, re.M)
    return norm(re.sub(r"(?i)\b(re|fw|fwd)\b:?", "", m.group(1) if m else ""))


def find(body: str, index: dict[str, list[tuple[str, str]]]) -> set[str]:
    """Keys of the sentences that occur in a message body."""
    b = norm(body)
    found = set()
    for j in range(len(b) - KEY + 1):
        for key, s in index.get(b[j:j + KEY], ()):
            if b.startswith(s, j):
                found.add(key)
    return found


def build_index(files: dict[str, list[str]]) -> tuple[dict[str, list[tuple[str, str]]], dict[str, int]]:
    index: dict[str, list[tuple[str, str]]] = {}
    lengths = {}
    for name, texts in files.items():
        for i, t in enumerate(texts):
            s = norm(t.replace("$LINK", ""))
            lengths[f"{name}:{i}"] = len(s)
            if len(s) >= KEY:
                index.setdefault(s[:KEY], []).append((f"{name}:{i}", s))
    return index, lengths


def main(archive: str, out: str) -> None:
    index, lengths = build_index({"train": [t for t, _ in load("pool")], "test": [t for t, _ in load("public-test")]})
    hits: dict[str, list] = {}
    t0, n = time.time(), 0
    with tarfile.open(archive, "r|gz") as tf:
        for mem in tf:
            if not mem.isfile():
                continue
            n += 1
            head, _, body = tf.extractfile(mem).read().decode("latin-1").replace("\r\n", "\n").partition("\n\n")
            for key in find(body[:200000], index):
                found = hits.setdefault(key, [])
                if len(found) < CAP:
                    found.append([mem.name, subject_key(head)])
            if n % 50000 == 0:
                print(n, "messages,", len(hits), "sentences found,", round(time.time() - t0), "s", flush=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"messages": n, "lengths": lengths, "hits": hits}, f)
    for name in ("train", "test"):
        keys = [k for k in lengths if k.startswith(name)]
        long = [k for k in keys if lengths[k] >= KEY]
        print(f"{name}: {len(keys)} rows, {len(long)} long enough to search, {sum(k in hits for k in long)} found")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
