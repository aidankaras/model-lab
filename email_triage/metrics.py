"""Binary important/not metrics and result assembly (stdlib only, offline)."""
from __future__ import annotations

import json
import math
import statistics

REQUIRED_FIELDS = ("tid", "name", "from", "subject", "snippet", "date", "labels", "split", "gold", "prod")


def load_rows(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def check_schema(rows: list[dict]) -> None:
    for r in rows:
        # gold labels exist only for the held-out test split; train labels live in a separate TSV
        missing = [k for k in REQUIRED_FIELDS if k not in r and not (k == "gold" and r.get("split") == "train")]
        if missing:
            raise ValueError(f"row {r.get('tid')!r} missing {missing}")
        if r["split"] not in ("train", "test"):
            raise ValueError(f"bad split {r['split']!r}")


def prf(preds: list[dict]) -> dict:
    """preds: [{'gold': 0/1, 'pred': 0/1, 'ms': float}]. Returns acc/precision/recall/f1/confusion/latency.

    Latency percentiles use the nearest-rank rule and keep one decimal, so sub-millisecond systems
    are not rounded to a whole number.
    """
    if not preds:
        raise ValueError("prf() needs at least one prediction")
    tp = sum(1 for p in preds if p["gold"] and p["pred"])
    fp = sum(1 for p in preds if not p["gold"] and p["pred"])
    fn = sum(1 for p in preds if p["gold"] and not p["pred"])
    tn = sum(1 for p in preds if not p["gold"] and not p["pred"])
    n = len(preds)
    ms = sorted(p["ms"] for p in preds)
    return dict(
        acc=round((tp + tn) / n, 3),
        precision=round(tp / max(tp + fp, 1), 3),
        recall=round(tp / max(tp + fn, 1), 3),
        f1=round(2 * tp / max(2 * tp + fp + fn, 1), 3),
        tp=tp, fp=fp, fn=fn, tn=tn,
        p50_ms=round(statistics.median(ms), 1),
        p95_ms=round(ms[math.ceil(0.95 * n) - 1], 1),
    )


def bootstrap_ci(preds: list[dict], metric: str = "acc", n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% percentile bootstrap CI for a prf() metric, resampling emails with replacement.

    With the default 2000 resamples this trims 50 values from each end (indices 50 and 1949).
    """
    import random

    rng = random.Random(seed)
    n = len(preds)
    vals = sorted(prf([preds[rng.randrange(n)] for _ in range(n)])[metric] for _ in range(n_boot))
    return round(vals[int(0.025 * n_boot)], 3), round(vals[int(0.975 * n_boot) - 1], 3)


def discordant(a: list[dict], b: list[dict]) -> tuple[int, int]:
    """(emails a got right and b got wrong, emails b got right and a got wrong) for paired predictions."""
    if len(a) != len(b):
        raise ValueError(f"paired comparison needs predictions on the same emails; got {len(a)} vs {len(b)}")
    b01 = sum(1 for x, y in zip(a, b) if (x["pred"] == x["gold"]) and (y["pred"] != y["gold"]))
    b10 = sum(1 for x, y in zip(a, b) if (x["pred"] != x["gold"]) and (y["pred"] == y["gold"]))
    return b01, b10


def mcnemar_exact_p(b01: int, b10: int) -> float:
    """Exact two-sided McNemar p-value from the two discordant counts (binomial test at 1/2)."""
    from math import comb

    n, k = b01 + b10, min(b01, b10)
    if n == 0:
        return 1.0
    return round(min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n), 4)


def mcnemar_p(a: list[dict], b: list[dict]) -> float:
    """Exact two-sided McNemar p-value for paired predictions a vs b on the same emails (same order)."""
    return mcnemar_exact_p(*discordant(a, b))


def acc_diff_ci(b01: int, b10: int, n: int, z: float = 1.96) -> tuple[float, tuple[float, float]]:
    """Accuracy of a minus accuracy of b on the same n emails, with a 95% normal-approximation interval.

    Uses the standard error for the difference of two paired proportions,
    sqrt(b01 + b10 - (b01 - b10)**2 / n) / n, which depends only on the discordant counts.
    """
    diff = (b01 - b10) / n
    se = math.sqrt(b01 + b10 - (b01 - b10) ** 2 / n) / n
    return round(diff, 3), (round(diff - z * se, 3), round(diff + z * se, 3))


def discordant_splits(right_a: int, right_b: int, n: int, p: float) -> list[tuple[int, int]]:
    """Every (a right & b wrong, a wrong & b right) split that fits both correct counts and a stored McNemar p.

    Used when only summary counts are public: if exactly one split fits, the paired difference follows from it.
    """
    d = right_a - right_b
    out = []
    for b10 in range(n + 1):
        b01 = b10 + d
        if 0 <= b01 <= min(right_a, n - right_b) and b10 <= min(right_b, n - right_a) and mcnemar_exact_p(b01, b10) == p:
            out.append((b01, b10))
    return out


def lora_minus(results: dict, other: str) -> tuple[float, tuple[float, float]] | None:
    """LoRA's accuracy minus `other`'s with its 95% interval, from a results file.

    Read directly when the file has it (runs of make_results since the paired difference was added); otherwise
    derived from the unique discordant split, or None when several splits fit the stored p-value.
    """
    stored = results.get("acc_diff_vs_lora", {}).get(other)
    if stored:
        return stored["lora_minus_other"], tuple(stored["ci95"])
    m, n = results["models"], results["test_n"]
    splits = discordant_splits(m["lora"]["tp"] + m["lora"]["tn"], m[other]["tp"] + m[other]["tn"], n,
                               results["mcnemar_p_vs_lora"][other])
    return acc_diff_ci(*splits[0], n) if len(splits) == 1 else None


def production_preds(rows: list[dict]) -> list[dict]:
    """The incumbent rules' stored decisions on the test split, scored against gold."""
    return [{"gold": r["gold"], "pred": r["prod"], "ms": 0} for r in rows if r["split"] == "test"]


def align_preds(mode: str, preds: list[dict], test_rows: list[dict], order: dict[str, int]) -> list[dict]:
    """Put preds in test-row order. Raise if any test email is missing, unknown, duplicated or has a different gold."""
    tids = [p.get("tid") for p in preds]
    if len(tids) != len(set(tids)):
        raise ValueError(f"{mode}: duplicate tids in predictions")
    missing, extra = set(order) - set(tids), set(tids) - set(order)
    if missing or extra:
        raise ValueError(f"{mode}: predictions do not match the test split "
                         f"(missing {sorted(missing)[:5]}, unknown {sorted(map(str, extra))[:5]})")
    p = sorted(preds, key=lambda x: order[x["tid"]])
    bad_gold = [x["tid"] for x, r in zip(p, test_rows) if x["gold"] != r["gold"]]
    if bad_gold:
        raise ValueError(f"{mode}: gold label differs from the dataset for {bad_gold[:5]}")
    return p


def build_results(rows: list[dict], model_preds: dict[str, dict]) -> dict:
    """model_preds: {'lora': {'base':..., 'preds': [...]}, ...} as written by triage_binary.py / baseline.py."""
    test_n = sum(1 for r in rows if r["split"] == "test")
    res = {
        "test_n": test_n,
        "ci": "95% percentile bootstrap over emails, 2000 resamples, seed 0",
        "gold": "labels for the held-out emails, from the GOLD.tsv given to prepare.py; record who made them",
        "train": "labels for the older emails, from the LABELS.tsv given to the training scripts; record who or what made them",
        "models": {},
    }
    prod = production_preds(rows)
    res["models"]["production-rules"] = dict(prf(prod), acc_ci=bootstrap_ci(prod), f1_ci=bootstrap_ci(prod, "f1"),
                                             latency="n/a (regex)", cost_usd=0)
    test_rows = [r for r in rows if r["split"] == "test"]
    order = {r["tid"]: i for i, r in enumerate(test_rows)}
    aligned = {}
    for mode, d in model_preds.items():
        meta = {k: v for k, v in d.items() if k not in ("preds", "mode")}
        p = align_preds(mode, d["preds"], test_rows, order)
        aligned[mode] = p
        res["models"][mode] = {**meta, **prf(p), "acc_ci": bootstrap_ci(p), "f1_ci": bootstrap_ci(p, "f1"),
                               "cost_usd": 0}
    if "lora" in aligned:
        others = {**{m: p for m, p in aligned.items() if m != "lora"}, "production-rules": prod}
        res["mcnemar_p_vs_lora"] = {m: mcnemar_p(aligned["lora"], p) for m, p in others.items()}
        res["acc_diff_vs_lora"] = {}
        for m, p in others.items():
            diff, ci = acc_diff_ci(*discordant(aligned["lora"], p), test_n)
            res["acc_diff_vs_lora"][m] = {"lora_minus_other": diff, "ci95": ci}
    return res
