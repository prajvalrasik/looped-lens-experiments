"""The two figures in the README.

two_hop_by_visit.png plots runs/per_visit.json (per_visit.py). known_vs_new_words.png uses the
numbers `eval_lens.py seen` printed, copied from NOTES.md.

    uv run --no-sync --with matplotlib python research/make_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).parent
FIGURES = HERE / "figures"

INK, MUTED, GRID, BAND = "#191919", "#666666", "#e3e3e3", "#f2f2f2"
PLAIN, TRAINED = "#8c8c8c", "#257de0"

# eval_lens.py seen, subjects held out: votes for the intermediate in %, plain lens then trained lens
SEEN = [
    ("Visit 24, word trained on elsewhere (343)", 10, 44),
    ("Visit 24, word never trained on (265)", 5, 5),
    ("Visit 36, word trained on elsewhere (343)", 27, 54),
    ("Visit 36, word never trained on (265)", 20, 18),
]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 10,
    "axes.edgecolor": GRID,
    "axes.labelcolor": MUTED,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "text.color": INK,
})


def heading(fig, title: str, subtitle: str) -> None:
    fig.text(0.06, 0.94, title, fontsize=12, fontweight="semibold", va="top")
    fig.text(0.06, 0.875, subtitle, fontsize=9.5, color=MUTED, va="top")


def two_hop_by_visit() -> None:
    rows = json.loads((HERE / "runs" / "per_visit.json").read_text())
    plain = [r["two_hop"] for r in rows if r["lens"] == "plain"]
    trained = [r["two_hop"] for r in rows if r["lens"] == "trained"]
    visits = range(len(plain))

    fig, ax = plt.subplots(figsize=(8, 4.4), dpi=200)
    fig.subplots_adjust(left=0.08, right=0.83, top=0.78, bottom=0.13)
    heading(fig, "Halfway through pass 2, trained lenses read the bridge on 49% of two-step questions",
            "976 two-step questions, each read by lenses that never saw its task family")
    for start, end, name in ((0, 5, "prelude"), (6, 17, "pass 1"), (18, 29, "pass 2"), (30, 41, "pass 3"), (42, 47, "coda")):
        if name.startswith("pass"):
            ax.axvspan(start - 0.5, end + 0.5, color=BAND, lw=0, zorder=0)
        ax.text((start + end) / 2, 76, name, ha="center", va="center", fontsize=9, color=MUTED)
    for edge in (17.5, 29.5):
        ax.axvline(edge, color="white", lw=2.5, zorder=1)
    ax.plot(visits, plain, color=PLAIN, lw=2, zorder=3)
    ax.plot(visits, trained, color=TRAINED, lw=2, zorder=4)
    ax.scatter([24, 24], [plain[24], trained[24]], s=40, color=[PLAIN, TRAINED], edgecolor="white", lw=1.2, zorder=5)
    ax.text(24, trained[24] + 4, f"{trained[24]:.0f}%", ha="center", fontsize=9)
    ax.text(24, plain[24] + 4, f"{plain[24]:.0f}%", ha="center", fontsize=9)
    ax.text(48.3, trained[-1], "trained lenses", va="center", fontsize=9.5, clip_on=False)
    ax.text(48.3, plain[-1], "plain logit lens", va="center", fontsize=9.5, clip_on=False)

    ax.set_xlim(-0.5, 47.5)
    ax.set_ylim(0, 82)
    ax.set_xticks([0, 6, 12, 18, 24, 30, 36, 42, 47])
    ax.set_yticks([0, 20, 40, 60])
    ax.set_yticklabels(["0", "20%", "40%", "60%"])
    ax.set_xlabel("layer visit")
    ax.set_ylabel("votes for the bridge word")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    fig.savefig(FIGURES / "two_hop_by_visit.png")
    plt.close(fig)


def known_vs_new_words() -> None:
    fig, ax = plt.subplots(figsize=(8, 3.7), dpi=200)
    fig.subplots_adjust(left=0.36, right=0.95, top=0.75, bottom=0.15)
    heading(fig, "With subjects held out, the lens gains only on words it was trained on",
            "Votes for the intermediate on 608 test questions, plain logit lens vs trained lens")
    ys = [3.3, 2.5, 1.0, 0.2]
    for y, (_, before, after) in zip(ys, SEEN):
        ax.plot([before, after], [y, y], color=GRID, lw=3, zorder=1, solid_capstyle="round")
        ax.scatter([before], [y], s=70, color=PLAIN, edgecolor="white", lw=1.5, zorder=3)
        ax.scatter([after], [y], s=70, color=TRAINED, edgecolor="white", lw=1.5, zorder=4)
        if before == after:
            ax.text(after + 1.6, y, f"{before}%, no change", va="center", fontsize=9)
        else:
            low, high = sorted((before, after))
            ax.text(low - 1.6, y, f"{low}%", va="center", ha="right", fontsize=9)
            ax.text(high + 1.6, y, f"{high}%", va="center", fontsize=9)
    ax.set_yticks(ys)
    ax.set_yticklabels([label for label, _, _ in SEEN], color=INK)
    ax.set_xlim(0, 62)
    ax.set_ylim(-0.4, 3.9)
    ax.set_xticks([0, 20, 40, 60])
    ax.set_xticklabels(["0", "20%", "40%", "60%"])
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    dots = [Line2D([], [], marker="o", ls="", markersize=8, color=c, markeredgecolor="white") for c in (PLAIN, TRAINED)]
    ax.legend(dots, ["plain logit lens", "trained lens"], loc="lower right", frameon=False, fontsize=9, handletextpad=0.3)
    fig.savefig(FIGURES / "known_vs_new_words.png")
    plt.close(fig)


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    two_hop_by_visit()
    known_vs_new_words()
    print("wrote", ", ".join(sorted(p.name for p in FIGURES.glob("*.png"))))
