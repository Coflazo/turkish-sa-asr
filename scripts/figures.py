"""Draw the report's figures from results/ into docs/figures, one light and one dark SVG each.

    python scripts/figures.py [--check]

--check redraws every figure in memory and exits 1 if a file on disk differs, so CI catches a figure that no longer
matches the numbers. Backgrounds are transparent so the SVGs sit on GitHub's own page color.
"""

import json
import sys
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/figures"
FONT = '-apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans", Helvetica, Arial, sans-serif'

# Colors come from Sanzo Wada's Dictionary of Color Combinations (mattdesl/dictionary-of-colour-combinations).
# Kashgari is Sea Green, a Turkic turquoise. Bitig is Ochre Red, the terracotta of the Antioch mosaics in Hatay, which
# Wada's combination 283 pairs with a turquoise. The turquoise has only 2.6:1 contrast on white, which is why every
# mark keeps a visible label. The baseline, whisper-large-v3, takes a Wada gray (Slate Color, Neutral Gray) and no hue.
THEMES = {
    "light": {
        "kashgari": "#00b49b",
        "bitig": "#ab544d",
        "base": "#34454c",
        "ink": "#1f2328",
        "muted": "#59636e",
        "grid": "#e7e7e7",
        "axis": "#c2c2c2",
        "page": "#ffffff",
        "tint_kashgari": "#e0f6f3",
        "tint_bitig": "#f5eaea",
        "tint_base": "#ebeced",
    },
    "dark": {
        "kashgari": "#00b49b",
        "bitig": "#ab544d",
        "base": "#b6bfc1",
        "ink": "#f0f6fc",
        "muted": "#9198a1",
        "grid": "#262c36",
        "axis": "#3d444d",
        "page": "#0d1117",
        "tint_kashgari": "#0a3534",
        "tint_bitig": "#302023",
        "tint_base": "#21262b",
    },
}
OURS = {"kashgari": "Kashgari Large 1.0", "bitig": "Bitig Large 1.0"}
SETS = {
    "fleurs_tr_test": "FLEURS",
    "cv17_tr_test": "Common Voice",
    "worldspeech_tr_heldout": "Parliament",
    "mediaspeech_tr": "MediaSpeech",
}
RIVALS = {
    "whisper-large-v3 (sealed run)": "openai/whisper-large-v3 (CTranslate2, as ours)",
    "openai/whisper-large-v3": "openai/whisper-large-v3 (Transformers)",
    "Speechmatics (batch API, enhanced)": "Speechmatics batch API (enhanced)",
    "Google gemini-3.5-transcribe (free tier, joined requests)": "Gemini 3.5 Transcribe (28 joined requests)",
    "Banafo/Kroko-ASR:Kroko-TR-Community-128-L-Streaming-001": "Banafo/Kroko-ASR, TR community 128",
    "Banafo/Kroko-ASR:Kroko-TR-Community-64-L-Streaming-001": "Banafo/Kroko-ASR, TR community 64",
}


def svg(w, h, title, desc, body):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" '
        f'font-family="{escape(FONT)}">\n<title>{escape(title)}</title>\n<desc>{escape(desc)}</desc>\n'
        + "\n".join(body)
        + "\n</svg>\n"
    )


def text(x, y, s, fill, size=12, anchor="start", weight=400):
    w = f' font-weight="{weight}"' if weight != 400 else ""
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}"{w}>{escape(s)}</text>'
    )


def line(x1, y1, x2, y2, stroke, width=1):
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{width}"/>'


def legend(x, y, items, t):
    out = []
    for key, label in items:
        out.append(f'<circle cx="{x + 5:.1f}" cy="{y - 4:.1f}" r="5" fill="{t[key]}"/>')
        out.append(text(x + 15, y, label, t["muted"]))
        x += 15 + len(label) * 6.6 + 22
    return out


def forest(results, t):
    """Kashgari and Bitig minus each system on FLEURS, block bootstrap 95% interval, tr-norm-v1."""
    rows = results["sets"]["fleurs_tr_test"]["comparisons"]
    names = sorted(rows[OURS["kashgari"]], key=lambda r: rows[OURS["kashgari"]][r]["tr-norm-v1"]["block"]["diff"])
    lo, hi = -11.0, 1.5
    left, right, top, row_h = 330, 740, 46, 30
    h = top + row_h * len(names) + 52

    def x(v):
        return left + (v - lo) / (hi - lo) * (right - left)

    body = legend(left, 20, [("kashgari", "Kashgari"), ("bitig", "Bitig")], t)
    for v in range(-10, 2, 2):
        body.append(line(x(v), top - 6, x(v), top + row_h * len(names), t["grid"]))
        body.append(text(x(v), top + row_h * len(names) + 18, f"{v:+d}" if v else "0", t["muted"], 11, "middle"))
    body.append(line(x(0), top - 6, x(0), top + row_h * len(names), t["axis"], 1.5))
    for i, name in enumerate(names):
        y = top + row_h * i + row_h / 2
        body.append(text(left - 12, y + 4, RIVALS.get(name, name), t["ink"], 12, "end"))
        for dy, key in ((-5, "kashgari"), (5, "bitig")):
            b = rows[OURS[key]][name]["tr-norm-v1"]["block"]
            a, c = b["ci95"]
            body.append(line(x(a), y + dy, x(c), y + dy, t[key], 2))
            body.append(
                f'<circle cx="{x(b["diff"]):.1f}" cy="{y + dy:.1f}" r="4" fill="{t[key]}" '
                f'stroke="{t["page"]}" stroke-width="2"/>'
            )
    body.append(
        text(
            (left + right) / 2,
            h - 10,
            "WER points, ours minus theirs, with 95% interval. Left of zero: ours lower.",
            t["muted"],
            11,
            "middle",
        )
    )
    desc = "; ".join(
        f"{RIVALS.get(n, n)}: Kashgari {rows[OURS['kashgari']][n]['tr-norm-v1']['block']['diff']:+.2f}, "
        f"Bitig {rows[OURS['bitig']][n]['tr-norm-v1']['block']['diff']:+.2f}"
        for n in names
    )
    return svg(760, h, "WER difference on FLEURS Turkish test", desc, body)


def sealed(results, t):
    """WER of whisper-large-v3, Kashgari and Bitig on the four test sets, as horizontal bars."""
    errors = json.loads((ROOT / "results/error_analysis.json").read_text(encoding="utf-8"))["sets"]
    systems = [("base", "whisper-large-v3"), ("kashgari", "kashgari-large-v1.0"), ("bitig", "bitig-large-v1.0")]
    left, right, top, bar, gap, group_gap = 120, 700, 46, 16, 2, 22
    hi = 12.0
    group_h = len(systems) * (bar + gap) - gap
    h = top + len(SETS) * (group_h + group_gap) - group_gap + 40

    def x(v):
        return left + v / hi * (right - left)

    body = legend(left, 20, [("base", "whisper-large-v3"), ("kashgari", "Kashgari"), ("bitig", "Bitig")], t)
    bottom = top + len(SETS) * (group_h + group_gap) - group_gap
    for v in range(0, 13, 2):
        body.append(line(x(v), top - 6, x(v), bottom, t["grid"]))
        body.append(text(x(v), bottom + 18, f"{v}%", t["muted"], 11, "middle"))
    for g, (name, label) in enumerate(SETS.items()):
        y0 = top + g * (group_h + group_gap)
        body.append(text(left - 12, y0 + group_h / 2 + 4, label, t["ink"], 12, "end", 600))
        for k, (key, system) in enumerate(systems):
            v = errors[name][system]["wer"]
            y = y0 + k * (bar + gap)
            w = x(v) - left
            # Square at the baseline, 4px round at the data end.
            body.append(
                f'<path d="M{left:.1f},{y:.1f} h{w - 4:.1f} a4,4 0 0 1 4,4 v{bar - 8} a4,4 0 0 1 -4,4 '
                f'h{-(w - 4):.1f} z" fill="{t[key]}"/>'
            )
            body.append(text(x(v) + 6, y + bar - 4, f"{v:.2f}", t["ink"], 11))
    body.append(line(left, top - 6, left, bottom, t["axis"]))
    body.append(
        text((left + right) / 2, h - 6, "Word error rate after tr-norm-v1. Lower is better.", t["muted"], 11, "middle")
    )
    desc = "; ".join(
        f"{label}: " + ", ".join(f"{s} {errors[n][s]['wer']:.2f}" for _, s in systems) for n, label in SETS.items()
    )
    return svg(760, h, "WER on the four test sets", desc, body)


def box(x, y, w, h, fill, lines, t, size=12, bold_first=False):
    out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{t[fill]}" stroke="{t["axis"]}"/>']
    y0 = y + h / 2 - (len(lines) - 1) * (size + 4) / 2 + size * 0.35
    for i, s in enumerate(lines):
        weight = 600 if bold_first and i == 0 else 400
        color = t["ink"] if i == 0 else t["muted"]
        out.append(text(x + w / 2, y0 + i * (size + 4), s, color, size, "middle", weight))
    return out


def arrow(x1, y1, x2, y2, t):
    return (
        f'<path d="M{x1},{y1} C{(x1 + x2) / 2},{y1} {(x1 + x2) / 2},{y2} {x2 - 6},{y2}" fill="none" '
        f'stroke="{t["muted"]}" stroke-width="1.5"/>'
        f'<path d="M{x2 - 7},{y2 - 4} L{x2},{y2} L{x2 - 7},{y2 + 4} z" fill="{t["muted"]}"/>'
    )


def approach(t):
    """What shipped: two data lines, one base model fine tuned into two models, and how they are scored."""
    body = []
    for x, title in ((20, "Training data"), (275, "Fine tuning"), (530, "Evaluation")):
        body.append(text(x, 26, title, t["ink"], 14, "start", 600))
    body += box(20, 50, 210, 64, "tint_base", ["Speech with licences", "that allow commercial use"], t)
    body += box(20, 150, 210, 64, "tint_base", ["Speech not cleared", "for commercial use"], t)
    body += box(275, 100, 210, 44, "tint_base", ["openai/whisper-large-v3"], t)
    body += box(275, 30, 210, 50, "tint_bitig", ["Bitig Large 1.0", "Apache 2.0"], t, bold_first=True)
    body += box(275, 164, 210, 50, "tint_kashgari", ["Kashgari Large 1.0", "research licence"], t, bold_first=True)
    body += box(530, 30, 210, 50, "tint_base", ["tr-norm-v1 normalizer", "same text rules for every system"], t)
    body += box(530, 100, 210, 50, "tint_base", ["4 sealed test sets", "scored once per frozen model"], t)
    body += box(530, 170, 210, 50, "tint_base", ["Paired block bootstrap", "95% intervals, protocol fixed first"], t)
    body.append(arrow(230, 82, 275, 55, t))
    body.append(arrow(230, 82, 275, 189, t))
    body.append(arrow(230, 182, 275, 189, t))
    body.append(line(380, 100, 380, 80, t["muted"], 1.5))
    body.append(line(380, 144, 380, 164, t["muted"], 1.5))
    body.append(arrow(485, 122, 530, 125, t))
    for y in (80, 150):
        body.append(line(635, y, 635, y + 20, t["muted"], 1.5))
    desc = (
        "Bitig is fine tuned from whisper-large-v3 on speech whose licences allow commercial use. Kashgari is fine "
        "tuned on part of that speech and on public speech not cleared for commercial use. Both are scored with the "
        "tr-norm-v1 normalizer on four sealed test sets, with paired block bootstrap intervals and a protocol fixed in "
        "advance."
    )
    return svg(760, 236, "How Kashgari and Bitig were made and scored", desc, body)


def render():
    results = json.loads((ROOT / "results/sealed_v4.json").read_text(encoding="utf-8"))
    out = {}
    for mode, t in THEMES.items():
        out[f"approach-{mode}.svg"] = approach(t)
        out[f"fleurs-{mode}.svg"] = forest(results, t)
        out[f"sets-{mode}.svg"] = sealed(results, t)
    return out


def main(check=False):
    stale = []
    for name, content in render().items():
        path = OUT / name
        if check:
            if not path.exists() or path.read_text(encoding="utf-8") != content:
                stale.append(name)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8", newline="\n")
    if stale:
        print("redraw with python scripts/figures.py:", ", ".join(stale))
        sys.exit(1)


if __name__ == "__main__":
    main("--check" in sys.argv)
