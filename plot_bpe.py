"""plot_bpe.py: draws results/darija_bpe.png from results/darija_bpe_compare.csv."""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))


def main() -> None:
    with open(os.path.join(HERE, "results", "darija_bpe_compare.csv"), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    names = [r["tokenizer"] for r in rows]
    ar = [float(r["tokens_per_sentence_arabic"]) for r in rows]
    lat = [float(r["tokens_per_sentence_latin"]) for r in rows]
    ink, ink2, grid = "#1f1f1f", "#6b6b6b", "#e6e6e6"
    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=150)
    y = list(range(len(names)))[::-1]
    h = 0.38
    ax.barh([i + h / 2 + 0.01 for i in y], ar, height=h, color="#257de0", label="Darija in Arabic script", zorder=3)
    ax.barh([i - h / 2 - 0.01 for i in y], lat, height=h, color="#f47230", label="Darija in Latin letters (Arabizi)", zorder=3)
    for i, a, l in zip(y, ar, lat):
        ax.text(a + 0.12, i + h / 2 + 0.01, f"{a:.1f}", va="center", fontsize=8, color=ink)
        ax.text(l + 0.12, i - h / 2 - 0.01, f"{l:.1f}", va="center", fontsize=8, color=ink)
    ax.set_yticks(y)
    ax.set_yticklabels(names, color=ink, fontsize=9)
    ax.tick_params(axis="x", colors=ink2, labelsize=9)
    ax.tick_params(length=0)
    ax.set_xlim(0, 14)
    ax.set_xlabel("Tokens per sentence, 4,881 held-out DODa sentences (lower is better)", color=ink2, fontsize=10)
    ax.grid(axis="x", color=grid, lw=0.8, zorder=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("A Darija-aware tokenizer against production tokenizers", color=ink, fontsize=12, loc="left", pad=12)
    ax.legend(frameon=False, fontsize=9, labelcolor=ink, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "results", "darija_bpe.png"), facecolor="white")


if __name__ == "__main__":
    main()
