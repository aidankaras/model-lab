"""Render passes per model under each grader (effort ladder) as a dependency-free SVG dot plot.

Rows are sorted by kimi's passes minus deepseek's, and the right-hand column states that gap, so the change
in ranking from grader to grader can be read without comparing dots.

Usage: python -m modellab.chart [RESULTS_DIR] [OUT.svg]   (defaults: results, docs/grader-passes.svg)
"""
from __future__ import annotations

import sys

from modellab.rollup import by_grader, load_result

# categorical slots 1-3, checked for colour-blind separation; shape is a second cue for each model
MODELS = {
    "kimi": ("kimi-k2.6", "#257de0", "circle"),
    "deepseek": ("deepseek-v4.1-flash", "#f47230", "square"),
    "glm": ("glm-5.3-flash", "#00b894", "diamond"),
}
INK, INK_2, GRID = "#191919", "#444444", "#dddddd"


def _marker(shape: str, x: float, y: float, color: str, hollow: bool) -> str:
    fill = "white" if hollow else color
    style = f'fill="{fill}" stroke="{color if hollow else "white"}" stroke-width="{2 if hollow else 1.5}"'
    if shape == "circle":
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5.5" {style}/>'
    if shape == "square":
        return f'<rect x="{x - 5:.1f}" y="{y - 5:.1f}" width="10" height="10" {style}/>'
    return f'<polygon points="{x:.1f},{y - 6.5:.1f} {x + 6.5:.1f},{y:.1f} {x:.1f},{y + 6.5:.1f} {x - 6.5:.1f},{y:.1f}" {style}/>'


def gap_text(kimi: int, deepseek: int) -> str:
    if kimi == deepseek:
        return "tied"
    return f"kimi by {kimi - deepseek}" if kimi > deepseek else f"deepseek by {deepseek - kimi}"


def render(results_dir: str = "results") -> str:
    graders = by_grader(results_dir)
    names = load_result(results_dir, "grader-robustness.json")["graders"]
    order = sorted(graders, key=lambda g: graders[g]["deepseek"]["passed"] - graders[g]["kimi"]["passed"])
    w, left, right, top, row_h = 680, 150, 150, 100, 46
    h = top + row_h * len(order) + 62
    runs = 36

    def x(v: float) -> float:
        return left + (w - left - right) * v / runs

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        f'font-family="sans-serif" font-size="12" fill="{INK}">',
        f'<rect width="{w}" height="{h}" fill="white"/>',
        '<text x="20" y="22" font-size="15" font-weight="bold">'
        'Passes out of 36 for the same answers, under five LLM graders</text>',
        f'<text x="20" y="41" fill="{INK_2}">Each row is one grader scoring the same answers: 36 per model '
        f'(6 tasks x 3 effort levels x 2 runs).</text>',
    ]
    for lx, (label, color, shape) in zip((20, 120, 290), MODELS.values()):
        parts.append(_marker(shape, lx + 6, 60, color, False))
        parts.append(f'<text x="{lx + 16}" y="64">{label}</text>')
    lx = 425
    parts.append(_marker("square", lx + 6, 60, MODELS["deepseek"][1], True))
    parts.append(f'<text x="{lx + 16}" y="64">grader from the same family</text>')
    bottom = top + row_h * len(order)
    for t in (0, 9, 18, 27, 36):
        parts.append(f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top - 8}" y2="{bottom}" stroke="{GRID}"/>')
        parts.append(f'<text x="{x(t):.1f}" y="{bottom + 16}" text-anchor="middle">{t}</text>')
    parts.append(f'<text x="{x(runs / 2):.1f}" y="{bottom + 34}" text-anchor="middle">'
                 f'Answers passed (out of {runs} per model)</text>')
    parts.append(f'<text x="{w - right + 26}" y="{top - 14}" font-weight="bold">kimi vs deepseek</text>')
    for i, g in enumerate(order):
        per = graders[g]
        cy = top + row_h * i + row_h / 2 - 4
        parts.append(f'<text x="{left - 12}" y="{cy + 4:.1f}" text-anchor="end">{names[g].split("/")[-1]}</text>')
        parts.append(f'<text x="{w - right + 26}" y="{cy + 4:.1f}">'
                     f'{gap_text(per["kimi"]["passed"], per["deepseek"]["passed"])}</text>')
        for j, (m, (_, color, shape)) in enumerate(MODELS.items()):
            yy = cy + (j - 1) * 11
            if m not in per:
                parts.append(f'<text x="{x(0) + 6:.1f}" y="{yy + 4:.1f}" fill="{INK_2}" font-size="10">'
                             f'{m} not graded</text>')
                continue
            v = per[m]
            parts.append(_marker(shape, x(v["passed"]), yy, color, v["same_family"]))
            parts.append(f'<text x="{x(v["passed"]) + 9:.1f}" y="{yy + 4:.1f}" font-size="10">{v["passed"]}</text>')
    parts.append(f'<text x="20" y="{h - 8}" fill="{INK_2}" font-size="11">Source: results/grader-robustness.json. '
                 f'No grader was checked against human labels.</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def main(results_dir: str = "results", out_path: str = "docs/grader-passes.svg") -> None:
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(render(results_dir) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:3])
