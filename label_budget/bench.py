"""Raw timings for the engineering table: one system per process, so peak memory belongs to that system alone.

Usage: python -m label_budget.bench SYSTEM OUT.json [--threads 8]     SYSTEM: tfidf, embed or lora

Uses draw 0 at N = 256 with the first listed setting. Measures loading, training on the 256 sentences, size on disk of
what has to be shipped, and the time for one sentence at a time (5 warm-up calls, then 100 training-side sentences the
model has not seen). Saves every raw time. Peak memory is the process's peak resident size, Python included.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import platform
import sys
import tempfile
import time
from pathlib import Path

from label_budget import systems as S
from label_budget.data import SPLIT, load
from label_budget.run import draw_rows

N, WARM, CALLS = 256, 5, 100


def peak_mb() -> float:
    if sys.platform != "win32":
        import resource

        kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return kb / (1024 * 1024 if sys.platform == "darwin" else 1024)
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
            (k, ctypes.c_size_t) for k in ("peak_ws", "ws", "qpp", "qp", "qpnp", "qnp", "pf", "ppf")]

    c = Counters()
    c.cb = ctypes.sizeof(c)
    k = ctypes.windll.kernel32
    k.GetCurrentProcess.restype = ctypes.c_void_p
    ok = ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(k.GetCurrentProcess()), ctypes.byref(c), c.cb)
    return c.peak_ws / 1e6 if ok else float("nan")


def dir_mb(p: Path) -> float:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e6


def base_model_mb() -> float:
    from huggingface_hub import snapshot_download

    return dir_mb(Path(snapshot_download(S.MODEL, revision=S.REVISION, local_files_only=True)))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("system", choices=list(S.SETTINGS))
    ap.add_argument("out")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args(argv)
    pool = load("pool")
    train = json.loads(SPLIT.read_text(encoding="utf-8"))["train"]
    rows = draw_rows("main", N, 0, train)
    x, y = [pool[r][0] for r in rows], [pool[r][1] for r in rows]
    taken = set(rows)
    new = [pool[r][0] for r in train if r not in taken][:WARM + CALLS]
    setting = S.SETTINGS[a.system][0]
    import sklearn.feature_extraction.text  # noqa: F401  (imports stay out of the training time)
    import sklearn.linear_model  # noqa: F401
    import sklearn.pipeline  # noqa: F401
    import sklearn.preprocessing  # noqa: F401

    clock = time.perf_counter
    rec = {"system": a.system, "n": N, "setting": setting, "threads": a.threads}
    with tempfile.TemporaryDirectory() as tmp:
        if a.system == "tfidf":
            t0 = clock()
            clf = S.fit_tfidf(x, y, setting)
            rec["train_s"] = clock() - t0
            (Path(tmp) / "m.pkl").write_bytes(pickle.dumps(clf))
            rec["own_mb"], rec["base_mb"] = dir_mb(Path(tmp)), 0.0

            def one(t):
                return clf.predict([t])[0]
        else:
            import torch

            torch.set_num_threads(a.threads)
            if a.system == "embed":
                from transformers import AutoModel

                t0 = clock()
                tok = S.tokenizer()
                m = AutoModel.from_pretrained(S.MODEL, revision=S.REVISION, dtype=torch.float32).eval()
                rec["load_s"] = clock() - t0

                def vec(t):
                    with torch.no_grad():
                        return m(**tok(t, return_tensors="pt", truncation=True, max_length=S.MAX_TOKENS)
                                 ).last_hidden_state.mean(1).numpy()
                import numpy as np

                t0 = clock()
                clf = S.fit_embed(np.concatenate([vec(t) for t in x]), y, setting)
                rec["train_s"] = clock() - t0
                (Path(tmp) / "m.pkl").write_bytes(pickle.dumps(clf))

                def one(t):
                    return clf.predict(vec(t))[0]
            else:
                t0 = clock()
                m, tok = S.train_lora(x, y, *setting, seed=0)
                rec["train_s"] = clock() - t0
                m.save_pretrained(tmp)
                m.eval()

                def one(t):
                    enc = tok(t, return_tensors="pt", truncation=True, max_length=S.MAX_TOKENS)
                    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
                        return int(m(**enc).logits.argmax())
            rec["own_mb"], rec["base_mb"] = dir_mb(Path(tmp)), base_model_mb()
        ms = []
        for t in new:
            t0 = clock()
            one(t)
            ms.append(round((clock() - t0) * 1000, 3))
    rec["one_sentence_ms"] = ms[WARM:]
    rec["peak_mb"] = peak_mb()
    for k in ("train_s", "load_s", "own_mb", "base_mb", "peak_mb"):
        if k in rec:
            rec[k] = round(rec[k], 2)
    rec["machine"] = {"cpu": platform.processor(), "logical_cores": os.cpu_count(), "system": platform.system(),
                      "python": platform.python_version()}
    Path(a.out).write_text(json.dumps(rec) + "\n", encoding="utf-8", newline="\n")
    mid = sorted(rec["one_sentence_ms"])[CALLS // 2]
    print(a.system, "train", rec["train_s"], "s, median", mid, "ms, peak", rec["peak_mb"], "MB, own",
          rec["own_mb"], "MB, base", rec["base_mb"], "MB")


if __name__ == "__main__":
    main()
