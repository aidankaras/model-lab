"""Render the email-triage accuracy/F1 chart as a dependency-free SVG.

Usage: python -m email_triage.chart results/email-triage/lora-triage.json docs/email-triage.svg
"""
from __future__ import annotations

import json
import sys

LABELS = {
    "production-rules": "Regex rules",
    "zeroshot": "Zero-shot 1.5B",
    "zeroshot-cal": "Zero-shot (cal.)",
    "tfidf": "TF-IDF + LogReg",
    "lora": "LoRA 0.5B",
}
COLORS = {"acc": "#257de0", "f1": "#f47230"}  # categorical slots 1-2, checked for colour-blind separation
INK, INK_2, GRID = "#191919", "#444444", "#dddddd"


def majority_rate(results: dict) -> tuple[float, str]:
    """Accuracy of always predicting the larger gold class, from any system's confusion counts."""
    m = next(iter(results["models"].values()))
    pos, neg = m["tp"] + m["fn"], m["fp"] + m["tn"]
    return max(pos, neg) / (pos + neg), ("important" if pos > neg else "skip")


def render(results: dict) -> str:
    models = [m for m in LABELS if m in results["models"]]
    w, h, left, right, top, plot_h = 680, 370, 64, 110, 84, 210
    group_w = (w - left - right) / len(models)
    bar_w = group_w * 0.3

    def y(v: float) -> float:
        return top + plot_h * (1 - v)

    base, (rate, cls) = top + plot_h, majority_rate(results)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        f'font-family="sans-serif" font-size="12" fill="{INK}">',
        f'<rect width="{w}" height="{h}" fill="white"/>',
        f'<text x="{left - 44}" y="22" font-size="15" font-weight="bold">'
        f'Email triage: accuracy and F1 on {results["test_n"]} held-out, hand-labeled emails</text>',
        f'<text x="{left - 44}" y="41" fill="{INK_2}">Whiskers: 95% bootstrap interval (2000 resamples). '
        f'Dashed line: always answering "{cls}".</text>',
    ]
    for k, (metric, name) in enumerate((("acc", "Accuracy"), ("f1", "F1 (important class)"))):
        lx = left + k * 110
        parts.append(f'<rect x="{lx}" y="55" width="12" height="12" fill="{COLORS[metric]}"/>')
        parts.append(f'<text x="{lx + 17}" y="65">{name}</text>')
    for t in (0, 0.25, 0.5, 0.75, 1.0):
        parts.append(f'<line x1="{left}" x2="{w - right}" y1="{y(t)}" y2="{y(t)}" stroke="{GRID}"/>')
        parts.append(f'<text x="{left - 6}" y="{y(t) + 4}" text-anchor="end">{t:.2f}</text>')
    parts.append(f'<text transform="translate(16 {top + plot_h / 2}) rotate(-90)" text-anchor="middle">'
                 f'Score (0 to 1)</text>')
    for i, m in enumerate(models):
        d = results["models"][m]
        gx = left + i * group_w + group_w * 0.2
        for j, metric in enumerate(("acc", "f1")):
            v, (lo, hi) = d[metric], d[f"{metric}_ci"]
            x = gx + j * (bar_w + 2)
            parts.append(f'<rect x="{x:.1f}" y="{y(v):.1f}" width="{bar_w:.1f}" height="{plot_h * v:.1f}" '
                         f'fill="{COLORS[metric]}"/>')
            cx = x + bar_w / 2
            parts.append(f'<line x1="{cx:.1f}" x2="{cx:.1f}" y1="{y(hi):.1f}" y2="{y(lo):.1f}" stroke="{INK}"/>')
            parts.append(f'<line x1="{cx - 4:.1f}" x2="{cx + 4:.1f}" y1="{y(hi):.1f}" y2="{y(hi):.1f}" stroke="{INK}"/>')
            parts.append(f'<line x1="{cx - 4:.1f}" x2="{cx + 4:.1f}" y1="{y(lo):.1f}" y2="{y(lo):.1f}" stroke="{INK}"/>')
            parts.append(f'<text x="{cx:.1f}" y="{y(hi) - 5:.1f}" text-anchor="middle" font-size="11">{v:.2f}</text>')
        lx = gx + bar_w + 1
        parts.append(f'<text x="{lx:.1f}" y="{base + 18}" text-anchor="middle">{LABELS[m]}</text>')
        if m == "zeroshot" and "scoring" not in d:  # the committed row predates the fixed label scoring
            parts.append(f'<text x="{lx:.1f}" y="{base + 33}" text-anchor="middle" fill="{INK_2}" font-size="11">'
                         f'(old scoring, needs rerun)</text>')
    parts.append(f'<line x1="{left}" x2="{w - right}" y1="{y(rate):.1f}" y2="{y(rate):.1f}" stroke="{INK}" '
                 f'stroke-dasharray="5 4"/>')
    parts.append(f'<text x="{w - right + 6}" y="{y(rate) - 2:.1f}">Always "{cls}"</text>')
    parts.append(f'<text x="{w - right + 6}" y="{y(rate) + 12:.1f}">accuracy {rate:.3f}</text>')
    parts.append(f'<line x1="{left}" x2="{w - right}" y1="{base}" y2="{base}" stroke="{INK}"/>')
    parts.append(f'<text x="{left - 44}" y="{h - 8}" fill="{INK_2}" font-size="11">Source: '
                 f'results/email-triage/lora-triage.json. Rules = stored decisions of an existing regex mail filter.'
                 f'</text>')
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
