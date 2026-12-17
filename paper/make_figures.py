"""Draw the paper's charts from results/ into paper/figures as vector PDFs.

    python paper/make_figures.py

Needs matplotlib. Every number comes from results/sealed_v4.json, results/paper_analysis.json or
results/error_analysis.json. The approach diagram is the report's own (scripts/figures.py), so it is not drawn here.
"""

import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

MINUS = chr(0x2212)


def latin_modern():
    """Latin Modern Sans from the TeX installation, so figure text matches the paper's own fonts."""
    try:
        for name in ("lmsans10-regular.otf", "lmsans10-bold.otf"):
            path = subprocess.run(["kpsewhich", name], capture_output=True, text=True, check=True).stdout.strip()
            font_manager.fontManager.addfont(path)
        return ["LM Sans 10"]
    except (OSError, subprocess.CalledProcessError):
        return ["DejaVu Sans"]


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper/figures"
sys.path.insert(0, str(ROOT / "scripts"))
from figures import RIVALS  # noqa: E402

SEALED = json.loads((ROOT / "results/sealed_v4.json").read_text(encoding="utf-8"))
ANALYSIS = json.loads((ROOT / "results/paper_analysis.json").read_text(encoding="utf-8"))["sets"]
ERRORS = json.loads((ROOT / "results/error_analysis.json").read_text(encoding="utf-8"))["sets"]

SETS = {
    "fleurs_tr_test": "FLEURS",
    "cv17_tr_test": "Common Voice 17",
    "worldspeech_tr_heldout": "Parliament",
    "mediaspeech_tr": "MediaSpeech",
}
SYSTEMS = ("whisper-large-v3", "kashgari-large-v1.0", "bitig-large-v1.0")
LABEL = {"whisper-large-v3": "whisper-large-v3", "kashgari-large-v1.0": "Kashgari", "bitig-large-v1.0": "Bitig"}
SEALED_NAME = {"kashgari-large-v1.0": "Kashgari Large 1.0", "bitig-large-v1.0": "Bitig Large 1.0"}
OURS = ("kashgari-large-v1.0", "bitig-large-v1.0")
# Colors come from Sanzo Wada's Dictionary of Color Combinations: Sea Green, a Turkic turquoise, for Kashgari, Ochre
# Red, the terracotta of the Antioch mosaics, for Bitig, and his Slate Color for the baseline. Every system also has
# its own marker, so print and color vision deficiency never rely on hue alone.
COLOR = {"whisper-large-v3": "#34454c", "kashgari-large-v1.0": "#00b49b", "bitig-large-v1.0": "#ab544d"}
MARKER = {"whisper-large-v3": "o", "kashgari-large-v1.0": "s", "bitig-large-v1.0": "^"}
INK, MUTED, GRID, TINT = "#1f2328", "#59636e", "#e7e7e7", "#d8dce0"
WIDE, NARROW = 5.5, 4.25  # inches: the text width of the paper and a narrower single figure

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": latin_modern(),
        "axes.unicode_minus": True,
        "font.size": 7.5,
        "axes.titlesize": 8,
        "axes.labelsize": 7.5,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK,
        "ytick.labelcolor": INK,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    }
)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", metadata={"Creator": None, "Producer": None, "CreationDate": None})
    plt.close(fig)
    print("wrote", f"paper/figures/{name}.pdf")


def system_legend(fig, systems=SYSTEMS, y=1.0):
    handles = [
        Line2D([], [], color=COLOR[s], marker=MARKER[s], markersize=4.5, linewidth=1.4, label=LABEL[s]) for s in systems
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, y), ncol=len(handles), handlelength=2.2)


def sets_wer():
    """WER of the three systems on the four sealed sets."""
    fig, ax = plt.subplots(figsize=(NARROW, 2.3))
    h = 0.26
    for g, name in enumerate(SETS):
        for k, s in enumerate(SYSTEMS):
            v = ERRORS[name][s]["wer"]
            y = g + (k - 1) * h
            ax.barh(y, v, height=h * 0.86, color=COLOR[s], linewidth=0)
            ax.text(v + 0.15, y, f"{v:.2f}", va="center", fontsize=6.5, color=INK)
    ax.set_yticks(range(len(SETS)), SETS.values())
    ax.invert_yaxis()
    ax.set_xlim(0, 12.8)
    ax.set_xlabel("WER (%) after tr-norm-v1")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    handles = [Patch(color=COLOR[s], label=LABEL[s]) for s in SYSTEMS]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    save(fig, "sets")


def forest():
    """Every pre-registered comparison: ours minus the rival, block bootstrap 95% interval, Holm wins filled."""
    rows = []
    for name, label in SETS.items():
        comps = SEALED["sets"][name]["comparisons"]
        rivals = sorted(
            {r for m in SEALED_NAME.values() for r, c in comps[m].items() if c},
            key=lambda r: (comps[SEALED_NAME[OURS[0]]].get(r) or comps[SEALED_NAME[OURS[1]]][r])["tr-norm-v1"]["block"][
                "diff"
            ],
        )
        rows.append((label, None))
        rows += [(name, r) for r in rivals]
    holm = {m: set(SEALED["verdicts"][SEALED_NAME[m]]["passed_after_holm"]) for m in OURS}
    fig, axes = plt.subplots(1, 2, figsize=(WIDE, 7.4), sharey=True)
    for ax, m in zip(axes, OURS, strict=True):
        for i, (name, rival) in enumerate(rows):
            if rival is None:
                continue
            c = SEALED["sets"][name]["comparisons"][SEALED_NAME[m]].get(rival)
            if not c:
                ax.text(0.98, i, "not run", transform=ax.get_yaxis_transform(), ha="right", va="center", color=MUTED)
                continue
            b = c["tr-norm-v1"]["block"]
            won = f"{name} / {rival}" in holm[m]
            ax.plot(b["ci95"], [i, i], color=COLOR[m], linewidth=1.3, solid_capstyle="round")
            ax.plot(
                b["diff"],
                i,
                MARKER[m],
                markersize=4.2,
                color=COLOR[m],
                markerfacecolor=COLOR[m] if won else "white",
                markeredgewidth=1.0,
            )
        ax.axvline(0, color=INK, linewidth=0.7)
        ax.set_xscale("symlog", linthresh=2, linscale=1)
        ax.set_xlim(-60, 14)
        ticks = [-40, -10, -2, 0, 2, 10]
        ax.set_xticks(ticks, [str(t).replace("-", MINUS) for t in ticks])
        ax.minorticks_off()
        ax.set_title(f"{LABEL[m]} minus system", color=INK)
        ax.set_xlabel("WER difference, points\n(symmetric log scale)")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(rows)), [n if r is None else RIVALS.get(r, r) for n, r in rows])
    for tick, (_, r) in zip(axes[0].get_yticklabels(), rows, strict=True):
        if r is None:
            tick.set_fontweight("bold")
    axes[0].tick_params(axis="y", length=0)
    axes[0].set_ylim(len(rows) - 0.5, -0.5)
    handles = [
        Line2D([], [], marker="s", color=MUTED, markerfacecolor=MUTED, linestyle="", label="win after Holm"),
        Line2D([], [], marker="s", color=MUTED, markerfacecolor="white", linestyle="", label="tie or loss"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.62, 1.0), ncol=2)
    fig.tight_layout()
    save(fig, "forest")


def bootstrap():
    """The resampled differences behind each headline interval."""
    fig, axes = plt.subplots(2, 4, figsize=(WIDE, 3.2), sharex="col")
    for col, name in enumerate(SETS):
        for row, m in enumerate(OURS):
            ax, b = axes[row][col], ANALYSIS[name]["bootstrap"][m]
            xs = [b["start"] + b["width"] * (k + 0.5) for k in range(len(b["counts"]))]
            ax.bar(xs, b["counts"], width=b["width"] * 0.92, color=COLOR[m], linewidth=0)
            lo, hi = b["ci95"]
            ax.axvspan(lo, hi, color=COLOR[m], alpha=0.10, linewidth=0)
            ax.axvline(0, color=INK, linewidth=0.7)
            ax.axvline(b["diff"], color=INK, linewidth=0.7, linestyle=(0, (2, 1.5)))
            ax.set_yticks([])
            ax.grid(visible=False)
            ax.spines["left"].set_visible(False)
            numbers = f"{b['diff']:+.2f} [{lo:+.2f}, {hi:+.2f}]".replace("-", MINUS)
            ax.set_title(f"{SETS[name]}\n{numbers}" if row == 0 else numbers, color=INK, fontsize=7)
            if col == 0:
                ax.set_ylabel(LABEL[m], color=INK)
        axes[1][col].set_xlabel("ours minus whisper-large-v3")
    fig.tight_layout(h_pad=0.6)
    save(fig, "bootstrap")


def blocks():
    """How much wider the block interval is than the utterance interval, over every comparison."""
    fig, ax = plt.subplots(figsize=(WIDE, 2.1))
    for g, name in enumerate(SETS):
        for k, m in enumerate(OURS):
            ratios = sorted(
                (c["tr-norm-v1"]["block"]["ci95"][1] - c["tr-norm-v1"]["block"]["ci95"][0])
                / (c["tr-norm-v1"]["utterance"]["ci95"][1] - c["tr-norm-v1"]["utterance"]["ci95"][0])
                for c in SEALED["sets"][name]["comparisons"][SEALED_NAME[m]].values()
                if c and "utterance" in c["tr-norm-v1"]
            )
            y = g + (k - 0.5) * 0.32
            ax.plot(ratios, [y] * len(ratios), MARKER[m], color=COLOR[m], markersize=3.6, alpha=0.75, markeredgewidth=0)
            med = ratios[len(ratios) // 2]
            ax.plot([med, med], [y - 0.13, y + 0.13], color=INK, linewidth=1.1)
        a = ANALYSIS[name]
        ax.text(
            1.02,
            g,
            f"{a['n_blocks']:,} blocks / {a['utterances']:,} utt.",
            transform=ax.get_yaxis_transform(),
            va="center",
            fontsize=6.5,
            color=MUTED,
        )
    ax.axvline(1, color=INK, linewidth=0.7)
    ax.set_yticks(range(len(SETS)), SETS.values())
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("width of the block interval / width of the utterance interval")
    handles = [Line2D([], [], marker=MARKER[m], color=COLOR[m], linestyle="", label=LABEL[m]) for m in OURS]
    handles.append(Line2D([], [], color=INK, linewidth=1.1, label="median"))
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    save(fig, "blocks")


def normalizers():
    """WER of each system under four normalizers."""
    hows = ("none", "generic", "tr-norm-v1", "tr-norm-v2")
    fig, axes = plt.subplots(1, 4, figsize=(WIDE, 2.2), sharey=False)
    for ax, name in zip(axes, SETS, strict=True):
        for s in SYSTEMS:
            v = [ANALYSIS[name]["wer_by_normalizer"][s][h] for h in hows]
            ax.plot(range(4), v, color=COLOR[s], marker=MARKER[s], markersize=3.8, linewidth=1.2)
        ax.set_xticks(range(4), ["none", "generic", "v1", "v2"])
        ax.set_title(SETS[name], color=INK)
        ax.set_ylim(0, None)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("WER (%)")
    system_legend(fig)
    fig.tight_layout()
    save(fig, "normalizers")


def outcomes():
    """Share of utterances where our model makes fewer, as many or more word errors than whisper-large-v3."""
    fig, ax = plt.subplots(figsize=(WIDE, 2.5))
    labels, y = [], 0
    for name in SETS:
        for m in OURS:
            o = ANALYSIS[name]["outcomes"][m]
            n = o["fewer_errors"] + o["same"] + o["more_errors"]
            left = 0
            for key, color in (("fewer_errors", COLOR[m]), ("same", TINT), ("more_errors", COLOR["whisper-large-v3"])):
                w = 100 * o[key] / n
                ax.barh(y, w, left=left, height=0.72, color=color, linewidth=0)
                if w > 6:
                    ax.text(
                        left + w / 2,
                        y,
                        f"{w:.0f}",
                        ha="center",
                        va="center",
                        fontsize=6.3,
                        color="white" if key != "same" else INK,
                    )
                left += w
            labels.append(f"{SETS[name]}, {LABEL[m]}")
            y += 1
        y += 0.4
    ticks = [i + 0.4 * (i // 2) for i in range(len(labels))]
    ax.set_yticks(ticks, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("utterances (%)")
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    handles = [
        Patch(color=COLOR["kashgari-large-v1.0"], label="fewer errors (Kashgari)"),
        Patch(color=COLOR["bitig-large-v1.0"], label="fewer errors (Bitig)"),
        Patch(color=TINT, label="as many"),
        Patch(color=COLOR["whisper-large-v3"], label="more errors"),
    ]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=4, handlelength=1.2)
    save(fig, "outcomes")


def length():
    """WER by reference length. Bins with fewer than 20 utterances are left out."""
    fig, axes = plt.subplots(1, 4, figsize=(WIDE, 2.2))
    for ax, name in zip(axes, SETS, strict=True):
        bins = [(k, v) for k, v in ANALYSIS[name]["wer_by_length"].items() if v["n"] >= 20]
        for s in SYSTEMS:
            ax.plot(
                range(len(bins)),
                [v[s] for _, v in bins],
                color=COLOR[s],
                marker=MARKER[s],
                markersize=3.8,
                linewidth=1.2,
            )
        ax.set_xticks(range(len(bins)), [k if not k.endswith("-") else k[:-1] + "+" for k, _ in bins])
        ax.set_title(SETS[name], color=INK)
        ax.set_ylim(0, None)
        ax.grid(axis="x", visible=False)
        ax.set_xlabel("reference words")
    axes[0].set_ylabel("WER (%)")
    system_legend(fig)
    fig.tight_layout()
    save(fig, "length")


def sessions():
    """WER per parliament session."""
    rows = ANALYSIS["worldspeech_tr_heldout"]["wer_by_session"]
    fig, ax = plt.subplots(figsize=(NARROW, 2.5))
    for i, r in enumerate(rows):
        ax.plot([r["kashgari-large-v1.0"], r["whisper-large-v3"]], [i, i], color=TINT, linewidth=2.2, zorder=1)
        for s in SYSTEMS:
            ax.plot(r[s], i, MARKER[s], color=COLOR[s], markersize=4.2, zorder=2)
    ax.set_yticks(range(len(rows)), [f"session {r['session']} ({r['n']} utt.)" for r in rows])
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xticks([4, 6, 8, 10, 15, 20, 40, 60], ["4", "6", "8", "10", "15", "20", "40", "60"])
    ax.minorticks_off()
    ax.set_xlabel("WER (%), log scale")
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    handles = [Line2D([], [], marker=MARKER[s], color=COLOR[s], linestyle="", label=LABEL[s]) for s in SYSTEMS]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    save(fig, "sessions")


def errors():
    """Word errors per 100 reference words, by the class they fall in."""
    classes = ("letters", "suffix", "other", "deleted", "inserted")
    fig, grid = plt.subplots(2, 3, figsize=(WIDE, 3.6), sharey=True)
    axes, spare = grid.flat[:5], grid.flat[5]
    w = 0.27
    for ax, cls in zip(axes, classes, strict=True):
        for k, s in enumerate(SYSTEMS):
            ax.bar(
                [g + (k - 1) * w for g in range(4)],
                [ERRORS[n][s][cls] for n in SETS],
                width=w * 0.88,
                color=COLOR[s],
                linewidth=0,
            )
        ax.set_xticks(range(4), ["FLEURS", "CV17", "Parl.", "Media"], fontsize=6.5)
        ax.set_title(cls, color=INK)
        ax.grid(axis="x", visible=False)
    for ax in grid[:, 0]:
        ax.set_ylabel("errors per 100 ref. words")
    spare.axis("off")
    spare.legend(handles=[Patch(color=COLOR[s], label=LABEL[s]) for s in SYSTEMS], loc="center", frameon=False)
    fig.tight_layout()
    save(fig, "errors")


def anatomy():
    """Reference length and block size per sealed set."""
    fig, axes = plt.subplots(2, 4, figsize=(WIDE, 3.2))
    for col, name in enumerate(SETS):
        a = ANALYSIS[name]
        panels = (("length_hist", "reference words"), ("block_size_hist", "utterances per block"))
        for row, (key, xlabel) in enumerate(panels):
            ax, bins = axes[row][col], a[key]
            ticks = [
                f"{b['lo']}" if b["lo"] == b["hi"] else f"{b['lo']}+" if b["hi"] is None else f"{b['lo']}-{b['hi']}"
                for b in bins
            ]
            ax.bar(range(len(bins)), [b["n"] for b in bins], width=0.8, color=MUTED, linewidth=0)
            ax.set_xticks(range(len(bins)), ticks, fontsize=6, rotation=45, ha="right", rotation_mode="anchor")
            ax.yaxis.get_major_locator().set_params(integer=True)
            ax.set_xlabel(xlabel)
            ax.grid(axis="x", visible=False)
            if row == 0:
                ax.set_title(f"{SETS[name]} ({a['utterances']:,} utt.)", color=INK)
        axes[0][col].set_ylabel("utterances" if col == 0 else "")
        axes[1][col].set_ylabel("blocks" if col == 0 else "")
    fig.tight_layout(h_pad=0.8)
    save(fig, "anatomy")


def scarcity():
    """Published hours of Turkish speech next to English and German, on a log scale."""
    rows = json.loads((ROOT / "results/public_data.json").read_text(encoding="utf-8"))["rows"]
    fig, ax = plt.subplots(figsize=(WIDE, 2.1))
    for y, r in enumerate(rows):
        ax.barh(y, r["hours"], height=0.62, color=INK if r["turkish"] else TINT, linewidth=0)
        ax.text(r["hours"] * 1.15, y, f"{r['hours']:,.0f}", va="center", fontsize=6.5, color=INK)
    ax.set_yticks(range(len(rows)), [r["label"] for r in rows])
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlim(5, 2e6)
    ax.set_xlabel("hours of transcribed speech (log scale)")
    ax.grid(axis="y", visible=False)
    for tick, r in zip(ax.get_yticklabels(), rows, strict=True):
        tick.set_fontweight("bold" if r["turkish"] else "normal")
    fig.tight_layout()
    save(fig, "scarcity")


def lines():
    """Kashgari minus Bitig on each sealed set, with the block interval under both normalizers."""
    fig, ax = plt.subplots(figsize=(NARROW, 1.9))
    names = list(SETS)
    for y, name in enumerate(names):
        kb = SEALED["sets"][name]["kashgari_minus_bitig"]
        for how, dy, face in (("tr-norm-v1", -0.12, INK), ("tr-norm-v2", 0.12, "white")):
            b = kb[how]["block"]
            ax.plot(b["ci95"], [y + dy] * 2, color=INK, linewidth=1.2, solid_capstyle="round")
            ax.plot(b["diff"], y + dy, "o", markersize=4.2, mfc=face, mec=INK, mew=1)
    ax.axvline(0, color=MUTED, linewidth=0.8, linestyle=(0, (3, 2)))
    ax.set_yticks(range(len(names)), [SETS[n] for n in names])
    ax.set_ylim(len(names) - 0.5, -1.1)
    ax.set_xlabel("Kashgari minus Bitig, WER points (95% block interval)")
    ax.grid(axis="y", visible=False)
    lo, hi = ax.get_xlim()
    ax.text(lo, -0.75, "Kashgari lower", ha="left", va="center", fontsize=6.5, color=MUTED)
    ax.text(hi, -0.75, "Bitig lower", ha="right", va="center", fontsize=6.5, color=MUTED)
    handles = [
        Line2D([], [], color=INK, marker="o", markerfacecolor=f, markeredgecolor=INK, linewidth=1.2, label=h)
        for h, f in (("tr-norm-v1", INK), ("tr-norm-v2", "white"))
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, handlelength=2.2)
    fig.tight_layout()
    save(fig, "lines")


if __name__ == "__main__":
    figures = (sets_wer, forest, bootstrap, blocks, normalizers, outcomes, length, sessions, errors, anatomy)
    for draw in (*figures, scarcity, lines):
        draw()
