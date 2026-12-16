"""Tables and the figure of the label-budget study, from results/label-budget/summary.json and the raw timings.

Usage: python -m label_budget.report      prints every table and redraws docs/label-budget.svg

reproduce.py --check compares both with the committed pages.
"""
from __future__ import annotations

import functools
import json
import math
import statistics
from pathlib import Path

from label_budget import analyze
from label_budget.analyze import DRAWS, GAP, NAMES, PRIMARY_N, RES, SYSTEMS

ORDER = ("tfidf", "embed", "lora")  # cheapest first
COLOR = {"lora": "#257de0", "embed": "#f47230", "tfidf": "#1c7a50"}  # checked for colour-blind separation
INK, INK_2, GRID, BAND = "#191919", "#555555", "#e3e3e3", "#f1f1f1"


@functools.lru_cache(maxsize=1)
def current() -> dict:
    """The unrounded results. Pages are formatted from these, never from numbers that were rounded before."""
    return analyze.summarize(*analyze.read())


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def gap(c: dict) -> str:
    return f"{100 * c['diff']:+.1f} ({100 * c['low']:+.1f} to {100 * c['high']:+.1f})"


def bench() -> dict[str, dict]:
    out = {}
    for s in ORDER:
        d = json.loads((RES / f"bench-{s}.json").read_text(encoding="utf-8"))
        ms = sorted(d["one_sentence_ms"])
        d["p50"], d["p95"] = statistics.median(ms), ms[math.ceil(0.95 * len(ms)) - 1]
        out[s] = d
    return out


def size(mb: float) -> str:
    return f"{mb / 1000:.1f} GB" if mb >= 950 else f"{mb * 1000:.0f} KB" if mb < 1 else f"{mb:.0f} MB"


def secs(x: float) -> str:
    return f"{x / 60:.1f} min" if x >= 90 else f"{x:.2f} s" if x < 10 else f"{x:.0f} s"


def primary_table(s: dict) -> list[str]:
    return ["| LoRA compared with | Accuracy gap in points (97.5% interval) | Reading under the plan |", "|---|---|---|"] + [
        f"| {NAMES[o]} | {gap(s['primary'][o])} | {s['primary'][o]['verdict']} |" for o in ("tfidf", "embed")]


def levels_table(s: dict) -> list[str]:
    head = ["| Labels in total | Draws | " + " | ".join(NAMES[k] for k in ORDER) + " |", "|---|---|---|---|---|"]
    return head + [f"| {n}{' (planned)' if n == PRIMARY_N else ''} | {k} | " + " | ".join(
        f"{pct(s['levels'][str(n)][m]['acc'])} (F1 {s['levels'][str(n)][m]['f1']:.2f})" for m in ORDER) + " |"
        for n, k in DRAWS.items()]


def cost_table(s: dict) -> list[str]:
    b = bench()
    rows = ["| | " + " | ".join(NAMES[k] for k in ORDER) + " |", "|---|---|---|---|"]
    rows.append("| Training once on 256 sentences | " + " | ".join(
        secs(b[k]["train_s"]) + (", nearly all embedding" if k == "embed" else "") for k in ORDER) + " |")
    rows.append("| Trying six settings, then training | " + " | ".join(
        secs(s["time_s"][k][str(PRIMARY_N)]["tune_s"] + s["time_s"][k][str(PRIMARY_N)]["fit_s"])
        + (" once embedded" if k == "embed" else "") for k in ORDER) + " |")
    rows.append("| One sentence, median / 95th percentile | " + " | ".join(
        f"{b[k]['p50']:.1f} / {b[k]['p95']:.1f} ms" for k in ORDER) + " |")
    rows.append("| Peak memory | " + " | ".join(size(b[k]["peak_mb"]) for k in ORDER) + " |")
    rows.append("| Size on disk | " + " | ".join(
        size(b[k]["own_mb"]) + (f" + {size(b[k]['base_mb'])} base model" if b[k]["base_mb"] else "") for k in ORDER) + " |")
    return rows


def sizes_table(s: dict) -> list[str]:
    return ["| Labels in total | LoRA minus TF-IDF | LoRA minus embeddings |", "|---|---|---|"] + [
        f"| {n} | {gap(c['tfidf'])} | {gap(c['embed'])} |" for n, c in s["other_sizes_exploratory"].items()]


def looks_table(s: dict) -> list[str]:
    rows = ["| Evaluated on | Sentences | Always the larger class | TF-IDF | Embeddings | LoRA | LoRA minus TF-IDF | LoRA minus embeddings |",
            "|---|---|---|---|---|---|---|---|"]
    main = {"rows": s["eval_rows"], "majority": s["eval_majority"], "levels": s["levels"][str(PRIMARY_N)], **s["primary"]}
    for name, d in (("All evaluation sentences (primary)", main), ("Found in the Enron archive (planned second look)",
                    s["enron_second_look"]), ("The dataset's own test file (exploratory)", s["public_test_exploratory"])):
        rows.append(f"| {name} | {d['rows']:,} | {pct(d['majority'])} | " + " | ".join(pct(d["levels"][k]["acc"]) for k in ORDER)
                    + f" | {gap(d['tfidf'])} | {gap(d['embed'])} |")
    return rows


def slices_table(s: dict) -> list[str]:
    rows = ["| Slice | Sentences | Labeled 1 | TF-IDF | Embeddings | LoRA | LoRA minus TF-IDF | LoRA minus embeddings |",
            "|---|---|---|---|---|---|---|---|"]
    return rows + [f"| {k} | {d['rows']:,} | {d['labeled_1']:.0%} | {pct(d['tfidf'])} | {pct(d['embed'])} | {pct(d['lora'])} | "
                   f"{gap(d['minus_tfidf'])} | {gap(d['minus_embed'])} |" for k, d in s["slices_exploratory"].items()]


def section() -> tuple[list[str], list[str], dict[str, list[str]]]:
    """(printed lines, problems, strings each page must contain)."""
    split, runs, slices = analyze.read()
    problems = analyze.validate(split, runs, slices)
    if problems:
        return ["Label-budget study: the committed files are not valid"], problems, {}
    s = current()
    if analyze.render(s) != (RES / "summary.json").read_text(encoding="utf-8"):
        problems.append("results/label-budget/summary.json differs from what the predictions give")
    readme = primary_table(s) + levels_table(s) + cost_table(s)
    w = s["without_shared_messages_after_scoring"]
    detail = sizes_table(s) + looks_table(s) + slices_table(s) + [
        f"{gap(w['tfidf'])} points over TF-IDF and {gap(w['embed'])} over embeddings"]
    for o in ("tfidf", "embed"):
        c = s["primary"][o]
        readme.append(f"{100 * c['diff']:+.1f} points (97.5% interval {100 * c['low']:+.1f} to {100 * c['high']:+.1f})")
    e = s["enron_second_look"]
    if "tfidf" in e:
        readme.append(f"{100 * e['tfidf']['diff']:+.1f} and {100 * e['embed']['diff']:+.1f} points")
    e = s["embed_minus_tfidf_exploratory"]
    readme.append(f"{100 * e['diff']:+.1f} points (97.5% interval {100 * e['low']:+.1f} to {100 * e['high']:+.1f})")
    lines = [f"Label-budget study: {s['eval_rows']:,} evaluation sentences, {len(runs)} runs", ""]
    for table in (primary_table, levels_table, cost_table, sizes_table, looks_table, slices_table):
        lines += table(s) + [""]
    return lines, problems, {"README.md": readme, "docs/label-budget-details.md": detail}


def mark(system: str, x: float, y: float, r: float, fill: str, opacity: float = 1) -> str:
    """Circle, square or triangle, so a system is never told apart by colour alone."""
    style = f'fill="{fill}" fill-opacity="{opacity}"' + (' stroke="white" stroke-width="1.5"' if opacity == 1 else "")
    if system == "lora":
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" {style}/>'
    if system == "embed":
        return f'<rect x="{x - r * .9:.1f}" y="{y - r * .9:.1f}" width="{r * 1.8:.1f}" height="{r * 1.8:.1f}" {style}/>'
    return f'<path d="M{x:.1f} {y - r * 1.15:.1f}L{x + r * 1.1:.1f} {y + r * .85:.1f}L{x - r * 1.1:.1f} {y + r * .85:.1f}Z" {style}/>'


def render_figure(s: dict, runs: list[dict], gold: str) -> str:
    w, h, top, base = 800, 372, 104, 316
    left, right = 52, 372  # left panel
    p0, p1 = 548, 780  # right panel
    names = 410  # where its row names start
    ns = list(DRAWS)
    acc = {(r["system"], r["n"], r["draw"]): sum(a == b for a, b in zip(r["eval"], gold)) / len(gold) for r in runs}
    lo = math.floor(min(min(acc.values()), s["eval_majority"]) * 20) / 20
    hi = math.ceil(max(acc.values()) * 20) / 20

    def x(n: int) -> float:
        return left + 34 + (right - left - 68) * ns.index(n) / (len(ns) - 1)

    def y(v: float) -> float:
        return base - (base - top) * (v - lo) / (hi - lo)

    p = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
         f'font-family="sans-serif" font-size="12" fill="{INK}">', f'<rect width="{w}" height="{h}" fill="white"/>',
         '<text x="20" y="22" font-size="15" font-weight="bold">Same labels, three ways to use them: '
         'accuracy on email sentences</text>']
    for k, m in enumerate(ORDER):
        lx = 20 + (0, 200, 430)[k]
        p += [mark(m, lx + 6, 41, 5, COLOR[m]), f'<text x="{lx + 18}" y="45">{NAMES[m]}</text>']
    p += ['<text x="20" y="74" font-weight="bold">Accuracy by labels in total</text>',
          f'<text x="20" y="90" fill="{INK_2}">small marks: single draws; line: mean</text>']
    p.append(f'<rect x="{x(PRIMARY_N) - 26:.1f}" y="{top}" width="52" height="{base - top}" fill="{BAND}"/>')
    steps = round((hi - lo) / 0.05)
    for i in range(steps + 1):
        v = lo + i * 0.05
        p += [f'<line x1="{left}" x2="{right}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="{GRID}"/>',
              f'<text x="{left - 7}" y="{y(v) + 4:.1f}" text-anchor="end" fill="{INK_2}">{100 * v:.0f}%</text>']
    m0 = s["eval_majority"]
    p += [f'<line x1="{left}" x2="{right}" y1="{y(m0):.1f}" y2="{y(m0):.1f}" stroke="{INK_2}" stroke-dasharray="4 3"/>',
          f'<text x="{right}" y="{y(m0) - 5:.1f}" text-anchor="end" fill="{INK_2}" font-size="11">always the larger class</text>']
    for n in ns:
        p.append(f'<text x="{x(n):.1f}" y="{base + 17}" text-anchor="middle">{n}</text>')
    p.append(f'<text x="{x(PRIMARY_N):.1f}" y="{base + 32}" text-anchor="middle" fill="{INK_2}" font-size="11">planned</text>')
    off = {"tfidf": -9, "embed": 0, "lora": 9}
    for m in ORDER:
        pts = [(x(n) + off[m], y(s["levels"][str(n)][m]["acc"])) for n in ns]
        for n in ns:
            for d in range(DRAWS[n]):
                p.append(mark(m, x(n) + off[m], y(acc[m, n, d]), 2.4, COLOR[m], 0.38))
        p.append(f'<polyline points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in pts)}" fill="none" stroke="{COLOR[m]}" stroke-width="2"/>')
        p += [mark(m, a, b, 5, COLOR[m]) for a, b in pts]

    rows = [("All sentences", None), ("vs TF-IDF", s["primary"]["tfidf"]), ("vs embeddings", s["primary"]["embed"])]
    if "tfidf" in s["enron_second_look"]:
        rows += [("Enron sentences only", None), ("vs TF-IDF", s["enron_second_look"]["tfidf"]),
                 ("vs embeddings", s["enron_second_look"]["embed"])]
    vals = [100 * c[k] for _, c in rows if c for k in ("low", "high")] + [0, 100 * GAP]
    g0, g1 = 2 * math.floor((min(vals) - 0.5) / 2), 2 * math.ceil((max(vals) + 0.5) / 2)

    def gx(v: float) -> float:
        return p0 + (p1 - p0) * (v - g0) / (g1 - g0)

    p += [f'<text x="{names}" y="74" font-weight="bold">LoRA minus the alternative, {PRIMARY_N} labels</text>',
          f'<text x="{names}" y="90" fill="{INK_2}">points of accuracy, 97.5% intervals</text>']
    for v in range(g0, g1 + 1, 2 if g1 - g0 <= 16 else 4):
        p += [f'<line x1="{gx(v):.1f}" x2="{gx(v):.1f}" y1="{top + 14}" y2="{base}" stroke="{GRID}"/>',
              f'<text x="{gx(v):.1f}" y="{base + 17}" text-anchor="middle" fill="{INK_2}">{v:+d}</text>'.replace("+0", "0")]
    p += [f'<line x1="{gx(0):.1f}" x2="{gx(0):.1f}" y1="{top + 14}" y2="{base}" stroke="{INK}"/>',
          f'<line x1="{gx(100 * GAP):.1f}" x2="{gx(100 * GAP):.1f}" y1="{top + 14}" y2="{base}" stroke="{INK}" stroke-dasharray="4 3"/>',
          f'<text x="{gx(100 * GAP):.1f}" y="{top + 8}" text-anchor="middle" font-size="11" fill="{INK_2}">smallest gap that matters</text>']
    step = (base - top - 22) / len(rows)
    for i, (name, c) in enumerate(rows):
        yy = top + 22 + step * (i + 0.5)
        if c is None:
            p.append(f'<text x="{names}" y="{yy + 6:.1f}" font-weight="bold" font-size="11">{name}</text>')
            continue
        other = "tfidf" if name.endswith("TF-IDF") else "embed"
        a, b, m = (gx(100 * c[k]) for k in ("low", "high", "diff"))
        p += [f'<text x="{names}" y="{yy + 4:.1f}">{name}</text>',
              f'<line x1="{a:.1f}" x2="{b:.1f}" y1="{yy:.1f}" y2="{yy:.1f}" stroke="{INK}" stroke-width="2"/>',
              mark(other, m, yy, 5, COLOR[other]),
              f'<text x="{m:.1f}" y="{yy - 9:.1f}" text-anchor="middle" font-size="11" stroke="white" stroke-width="4" '
              f'paint-order="stroke">{100 * c["diff"]:+.1f}</text>']
    p += [f'<text x="20" y="{h - 8}" fill="{INK_2}" font-size="11">{s["eval_rows"]:,} evaluation sentences. Labels in total include '
          'those used to choose settings. Sizes other than the planned one are exploratory.</text>', "</svg>"]
    return "\n".join(p) + "\n"


def figure(out: Path) -> None:
    split, runs, _ = analyze.read()
    out.write_text(render_figure(current(), runs, split["eval_labels"]), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    assert set(ORDER) == set(SYSTEMS)
    print("\n".join(section()[0]))
    figure(analyze.ROOT / "docs" / "label-budget.svg")
