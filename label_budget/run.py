"""Train and score one point at a time. Finished points are skipped, so a stopped run continues where it was.

Usage:
  python -m label_budget.run OUT_DIR [--plan main|pilot] [--only SYSTEM] [--n N] [--draw D] [--threads 8]

main   trains on draws from the training side and predicts every evaluation sentence and the public test file.
pilot  never touches the evaluation set: it trains on a draw and predicts training-side sentences the draw left out.

Each point writes OUT_DIR/<plan>-<system>-n<N>-d<draw>.json with the chosen setting, the tuning record, the
predictions as a 0/1 string, and raw times. Needs requirements-train.txt. No API key.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

from label_budget import systems as S
from label_budget.data import SPLIT, load

PLANS = {  # (labels in total, draws); the primary size comes first so it finishes first
    "main": [(256, 10), (128, 5), (64, 5), (512, 3)],
    "pilot": [(256, 4)],
}


def low_priority() -> None:
    if sys.platform == "win32":
        import ctypes

        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x00004000)  # below normal
    else:
        os.nice(10)


def draw_rows(plan: str, n: int, d: int, train: list[int]) -> list[int]:
    """The N training rows of one draw: a seeded random sample of the training side."""
    return sorted(random.Random(f"{plan}-{n}-{d}").sample(train, n))


def bits(p1) -> str:
    return "".join("1" if p > 0.5 else "0" for p in p1)


def embeddings(out: Path, name: str, texts: list[str]):
    """Frozen embeddings, computed once per file and kept in OUT_DIR."""
    import numpy as np

    f = out / f"embed-{name}.npz"
    if not f.exists():
        e = S.embed_texts(texts)
        with open(f.with_suffix(".tmp"), "wb") as fh:
            np.savez(fh, **e)
        os.replace(f.with_suffix(".tmp"), f)
    return np.load(f)


def run_point(system: str, n: int, d: int, rows: list[int], targets: dict[str, tuple[str, list[int]]],
              text: dict[str, list[str]], y: list[int], out: Path) -> dict:
    """targets: {'eval': ('pool', rows), ...}. Returns the record that is written to disk."""
    yt = [y[r] for r in rows]
    fit, check = S.inner_split(yt, seed=d)
    yf, yc = [yt[i] for i in fit], [yt[i] for i in check]
    t0 = time.perf_counter()
    if system == "lora":
        x = [text["pool"][r] for r in rows]
        tuning = S.tune_lora([x[i] for i in fit], yf, [x[i] for i in check], yc, seed=d)
        t1 = time.perf_counter()
        lr, ep = S.SETTINGS["lora"][S.pick(tuning)]
        m, tok = S.train_lora(x, yt, lr, ep, seed=d)

        def predict(name, idx):
            return S.lora_proba(m, tok, [text[name][i] for i in idx])
    else:
        if system == "tfidf":
            def feats(name, idx, setting):
                return [text[name][i] for i in idx]
            make = S.fit_tfidf
        else:
            emb = {name: embeddings(out, name, t) for name, t in text.items()}

            def feats(name, idx, setting):
                return emb[name][setting[0]][idx]
            make = S.fit_embed
        tuning = []
        for s in S.SETTINGS[system]:
            clf = make(feats("pool", [rows[i] for i in fit], s), yf, s)
            acc, loss = S.score(clf.predict_proba(feats("pool", [rows[i] for i in check], s))[:, 1].tolist(), yc)
            tuning.append({"setting": s, "acc": acc, "loss": loss})
        t1 = time.perf_counter()
        best = S.SETTINGS[system][S.pick(tuning)]
        clf = make(feats("pool", rows, best), yt, best)

        def predict(name, idx):
            return clf.predict_proba(feats(name, idx, best))[:, 1].tolist()
    t2 = time.perf_counter()
    rec = {"system": system, "n": n, "draw": d, "chosen": S.SETTINGS[system][S.pick(tuning)],
           "tuning": [{"setting": t["setting"], "acc": round(t["acc"], 4), "loss": round(t["loss"], 4)} for t in tuning],
           "tune_s": round(t1 - t0, 2), "fit_s": round(t2 - t1, 2)}
    for key, (name, idx) in targets.items():
        rec[key] = bits(predict(name, idx))
    rec["predict_s"] = round(time.perf_counter() - t2, 2)
    return rec


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--plan", choices=list(PLANS), default="main")
    ap.add_argument("--only", choices=list(S.SETTINGS))
    ap.add_argument("--n", type=int)
    ap.add_argument("--draw", type=int)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args(argv)
    low_priority()
    os.environ.setdefault("OMP_NUM_THREADS", str(a.threads))
    import torch

    torch.set_num_threads(a.threads)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    pool, test = load("pool"), load("public-test")
    text = {"pool": [t for t, _ in pool], "public-test": [t for t, _ in test]}
    y = [v for _, v in pool]
    group = dict(zip(split["train"], split["train_groups"]))
    import sklearn.linear_model  # noqa: F401  (import and embedding time stay out of the recorded times)
    import sklearn.pipeline  # noqa: F401
    for name, t in text.items():
        embeddings(out, name, t)
    for n, draws in PLANS[a.plan]:
        for d in range(draws):
            for system in ("tfidf", "embed", "lora"):
                if (a.only and system != a.only) or (a.n and n != a.n) or (a.draw is not None and d != a.draw):
                    continue
                f = out / f"{a.plan}-{system}-n{n}-d{d}.json"
                if f.exists():
                    continue
                rows = draw_rows(a.plan, n, d, split["train"])
                if a.plan == "main":
                    targets = {"eval": ("pool", split["eval"]), "public_test": ("public-test", list(range(len(test))))}
                else:
                    used = {group[r] for r in rows}
                    targets = {"left_out": ("pool", [r for r in split["train"] if group[r] not in used])}
                rec = run_point(system, n, d, rows, targets, text, y, out)
                tmp = f.with_suffix(".tmp")
                tmp.write_text(json.dumps(rec), encoding="utf-8")
                os.replace(tmp, f)
                print(f"{time.strftime('%H:%M:%S')} {f.stem} chosen {rec['chosen']} tune {rec['tune_s']} s, "
                      f"fit {rec['fit_s']} s, predict {rec['predict_s']} s", flush=True)


if __name__ == "__main__":
    main()
