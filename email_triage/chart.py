"""Render the email-triage accuracy/F1 chart as a dependency-free SVG.

Usage: python -m email_triage.chart results/email-triage/lora-triage.json docs/email-triage.svg

A system whose results predate the current scoring (the committed zero-shot row) is left out of the figure
and named in its footer; the README keeps its numbers in the notes.
"""
from __future__ import annotations

import json
import sys

from email_triage.metrics import lora_minus

LABELS = {
    "production-rules": "Existing regex filter",
    "zeroshot": "Zero-shot Qwen2.5-1.5B",
    "zeroshot-cal": "Zero-shot, calibrated",
    "tfidf": "TF-IDF + logistic regression",
    "lora": "LoRA-tuned Qwen2.5-0.5B",
}
COLORS = {"acc": "#257de0", "f1": "#f47230"}  # categorical slots 1-2, checked for colour-blind separation
INK, INK_2, GRID = "#191919", "#444444", "#dddddd"


def majority_rate(results: dict) -> tuple[float, str]:
    """Accuracy of always predicting the larger gold class, from any system's confusion counts."""
    m = next(iter(results["models"].values()))
    pos, neg = m["tp"] + m["fn"], m["fp"] + m["tn"]
    return max(pos, neg) / (pos + neg), ("important" if pos > neg else "skip")


def is_stale(key: str, d: dict) -> bool:
    """The committed zero-shot row was scored before the full-label scoring existed and has no `scoring` field."""
    return key == "zeroshot" and "scoring" not in d


def cost_note(d: dict) -> tuple[str, str]:
    """Two short lines under a system's name: training time and median latency per email."""
    if "train_seconds" not in d:
        return "stored decisions of the", "author's mail filter"
    return f"trains in {d['train_seconds']:g} s", f"median {d['p50_ms']:g} ms per email"


def render(results: dict) -> str:
    models = [m for m in LABELS if m in results["models"] and not is_stale(m, results["models"][m])]
    stale = [m for m in LABELS if m in results["models"] and is_stale(m, results["models"][m])]
    w, left, right, top, plot_h = 700, 56, 110, 84, 150
    base = top + plot_h
    h = base + 82
    group_w = (w - left - right) / len(models)
    bar_w = group_w * 0.3

    def y(v: float) -> float:
        return top + plot_h * (1 - v)

    rate, cls = majority_rate(results)
    pos = results["models"][models[0]]["tp"] + results["models"][models[0]]["fn"]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        f'font-family="sans-serif" font-size="12" fill="{INK}">',
        f'<rect width="{w}" height="{h}" fill="white"/>',
        f'<text x="20" y="22" font-size="15" font-weight="bold">'
        f'Private inbox: accuracy and F1 on {results["test_n"]} held-out, hand-labeled threads</text>',
        f'<text x="20" y="41" fill="{INK_2}">{pos} of {results["test_n"]} are important. Whiskers: 95% bootstrap '
        f'interval. Dashed line: always answering "{cls}".</text>',
    ]
    for k, (metric, name) in enumerate((("acc", "Accuracy"), ("f1", "F1 (important class)"))):
        lx = 20 + k * 110
        parts.append(f'<rect x="{lx}" y="53" width="12" height="12" fill="{COLORS[metric]}"/>')
        parts.append(f'<text x="{lx + 17}" y="63">{name}</text>')
    for t in (0, 0.25, 0.5, 0.75, 1.0):
        parts.append(f'<line x1="{left}" x2="{w - right}" y1="{y(t)}" y2="{y(t)}" stroke="{GRID}"/>')
        parts.append(f'<text x="{left - 6}" y="{y(t) + 4}" text-anchor="end">{t:.2f}</text>')
    parts.append(f'<text transform="translate(16 {top + plot_h / 2}) rotate(-90)" text-anchor="middle">'
                 f'Score (0 to 1)</text>')
    acc_x = {}
    for i, m in enumerate(models):
        d = results["models"][m]
        gx = left + i * group_w + group_w * 0.2
        for j, metric in enumerate(("acc", "f1")):
            v, (lo, hi) = d[metric], d[f"{metric}_ci"]
            x = gx + j * (bar_w + 2)
            parts.append(f'<rect x="{x:.1f}" y="{y(v):.1f}" width="{bar_w:.1f}" height="{plot_h * v:.1f}" '
                         f'fill="{COLORS[metric]}"/>')
            cx = x + bar_w / 2
            if metric == "acc":
                acc_x[m] = cx
            parts.append(f'<line x1="{cx:.1f}" x2="{cx:.1f}" y1="{y(hi):.1f}" y2="{y(lo):.1f}" stroke="{INK}"/>')
            parts.append(f'<line x1="{cx - 4:.1f}" x2="{cx + 4:.1f}" y1="{y(hi):.1f}" y2="{y(hi):.1f}" stroke="{INK}"/>')
            parts.append(f'<line x1="{cx - 4:.1f}" x2="{cx + 4:.1f}" y1="{y(lo):.1f}" y2="{y(lo):.1f}" stroke="{INK}"/>')
            parts.append(f'<text x="{cx:.1f}" y="{y(hi) - 5:.1f}" text-anchor="middle" font-size="11">{v:.2f}</text>')
        lx = gx + bar_w + 1
        parts.append(f'<text x="{lx:.1f}" y="{base + 18}" text-anchor="middle">{LABELS[m]}</text>')
        for k, note in enumerate(cost_note(d)):
            parts.append(f'<text x="{lx:.1f}" y="{base + 33 + 14 * k}" text-anchor="middle" fill="{INK_2}" '
                         f'font-size="11">{note}</text>')
    diff = lora_minus(results, "tfidf") if {"lora", "tfidf"} <= set(acc_x) else None
    if diff is not None:  # bracket over the two accuracy bars that the study compares
        d, (lo, hi) = diff
        by = y(max(results["models"][k]["acc_ci"][1] for k in ("lora", "tfidf"))) - 22
        x1, x2 = acc_x["tfidf"], acc_x["lora"]
        parts.append(f'<polyline points="{x1:.1f},{by + 6:.1f} {x1:.1f},{by:.1f} {x2:.1f},{by:.1f} {x2:.1f},{by + 6:.1f}" '
                     f'fill="none" stroke="{INK}"/>')
        parts.append(f'<text x="{(x1 + x2) / 2:.1f}" y="{by - 6:.1f}" text-anchor="middle">'
                     f'LoRA minus TF-IDF: {d * 100:+.1f} points (95% CI {lo * 100:+.1f} to {hi * 100:+.1f})</text>')
    parts.append(f'<line x1="{left}" x2="{w - right}" y1="{y(rate):.1f}" y2="{y(rate):.1f}" stroke="{INK}" '
                 f'stroke-dasharray="5 4"/>')
    parts.append(f'<text x="{w - right + 6}" y="{y(rate) - 2:.1f}">Always "{cls}"</text>')
    parts.append(f'<text x="{w - right + 6}" y="{y(rate) + 12:.1f}">accuracy {rate:.3f}</text>')
    parts.append(f'<line x1="{left}" x2="{w - right}" y1="{base}" y2="{base}" stroke="{INK}"/>')
    foot = "Source: results/email-triage/lora-triage.json."
    if stale:
        foot += f" Not shown: {', '.join(LABELS[m] for m in stale)} (older scoring method)."
    parts.append(f'<text x="20" y="{h - 8}" fill="{INK_2}" font-size="11">{foot}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def main(results_path: str, out_path: str) -> None:
    with open(results_path, encoding="utf-8") as f:
        svg = render(json.load(f))
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(svg + "\n")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
