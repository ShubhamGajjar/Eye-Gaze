"""Tiny hand-written SVG plots (no plotting dependency; byte-stable output for the same input)."""

from __future__ import annotations

from collections.abc import Sequence
from html import escape

import numpy as np

STATE_COLORS = {"target": "#1D9E75", "distractor": "#D85A30", "other": "#B4B2A9", "unknown": "#FFFFFF"}
SERIES = ["#378ADD", "#D4537E", "#7F77DD", "#BA7517"]


def _num(v: float) -> str:
    return f"{v:.1f}".rstrip("0").rstrip(".")


def document(width: int, height: int, body: Sequence[str], title: str) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" font-family="sans-serif" font-size="12">\n'
            f"<title>{escape(title)}</title>\n"
            f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>\n'
            + "\n".join(body) + "\n</svg>\n")


def text(x: float, y: float, s: str, anchor: str = "start", color: str = "#2C2C2A", size: int = 12) -> str:
    return f'<text x="{_num(x)}" y="{_num(y)}" text-anchor="{anchor}" fill="{color}" font-size="{size}">{escape(s)}</text>'


def rect(x: float, y: float, w: float, h: float, fill: str, stroke: str = "none") -> str:
    return f'<rect x="{_num(x)}" y="{_num(y)}" width="{_num(max(w, 0))}" height="{_num(h)}" fill="{fill}" stroke="{stroke}" stroke-width="0.5"/>'


def line(x1: float, y1: float, x2: float, y2: float, color: str = "#2C2C2A", dash: str = "") -> str:
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<line x1="{_num(x1)}" y1="{_num(y1)}" x2="{_num(x2)}" y2="{_num(y2)}" stroke="{color}" stroke-width="1"{d}/>'


def polylines(xs: np.ndarray, ys: np.ndarray, color: str, max_gap: float) -> list[str]:
    """One polyline per run of finite points; breaks at NaNs and at gaps wider than ``max_gap``."""
    out, run = [], []
    prev = None
    for x, y in zip(xs, ys, strict=True):
        if not (np.isfinite(x) and np.isfinite(y)) or (prev is not None and x - prev > max_gap):
            if len(run) > 1:
                out.append(run)
            run = []
        if np.isfinite(x) and np.isfinite(y):
            run.append((x, y))
            prev = x
    if len(run) > 1:
        out.append(run)
    return [f'<polyline fill="none" stroke="{color}" stroke-width="1.2" points="'
            + " ".join(f"{_num(a)},{_num(b)}" for a, b in r) + '"/>' for r in out]


def confusion(matrix: dict[str, dict[str, int]], rows: Sequence[str], cols: Sequence[str], title: str) -> str:
    """Heatmap of a confusion matrix: shade = share of the reference row, text = count and share."""
    left, top, cw, ch = 130, 64, 104, 44
    body = [text(left + cw * len(cols) / 2, 22, "predicted →", anchor="middle", color="#5F5E5A"),
            text(left - 8, top - 10, "reference ↓", anchor="end", color="#5F5E5A")]
    for j, c in enumerate(cols):
        body.append(text(left + cw * j + cw / 2, top - 10, c, anchor="middle"))
    for i, r in enumerate(rows):
        cells = matrix.get(r, {})
        total = sum(cells.values())
        y = top + ch * i
        body.append(text(left - 8, y + ch / 2 + 4, f"{r} ({total})", anchor="end"))
        for j, c in enumerate(cols):
            n = cells.get(c, 0)
            share = n / total if total else 0.0
            shade = _mix("#FFFFFF", "#0F6E56", share)
            body.append(rect(left + cw * j, y, cw - 2, ch - 2, shade, "#B4B2A9"))
            ink = "#FFFFFF" if share > 0.55 else "#2C2C2A"
            label = f"{n}" + (f" ({100 * share:.0f}%)" if total else "")
            body.append(text(left + cw * j + cw / 2, y + ch / 2 + 4, label, anchor="middle", color=ink))
    note_y = top + ch * len(rows) + 22
    body.append(text(left, note_y, "shade = share of the reference row; the diagonal is directionally correct",
                     color="#5F5E5A"))
    return document(left + cw * len(cols) + 20, note_y + 16, body, title)


def _mix(a: str, b: str, t: float) -> str:
    ca = [int(a[k:k + 2], 16) for k in (1, 3, 5)]
    cb = [int(b[k:k + 2], 16) for k in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * min(max(t, 0.0), 1.0)):02X}" for x, y in zip(ca, cb, strict=True))


def legend(x: float, y: float, items: Sequence[tuple[str, str]]) -> list[str]:
    out = []
    for label, color in items:
        out.append(rect(x, y - 9, 12, 10, color, "#888780"))
        out.append(text(x + 16, y, label))
        x += 22 + 7 * len(label)
    return out
