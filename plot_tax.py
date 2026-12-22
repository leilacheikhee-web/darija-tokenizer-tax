"""plot_tax.py: draws results/tokenizer_tax.png from results/tokenizer_tax.csv."""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))


def main() -> None:
    with open(os.path.join(HERE, "results", "tokenizer_tax.csv"), encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["tokenizer"] != "DarijaBERT"]  # encoder only, not an LLM
    rows.sort(key=lambda r: float(r["tax_arabic"]), reverse=True)
    names = [r["tokenizer"] for r in rows]
    ar = [float(r["tax_arabic"]) for r in rows]
    lat = [float(r["tax_latin"]) for r in rows]
    ink, ink2, grid = "#1f1f1f", "#6b6b6b", "#e6e6e6"
    fig, ax = plt.subplots(figsize=(9, 5.6), dpi=150)
    y = range(len(names))
    h = 0.38
    ax.barh([i + h / 2 + 0.01 for i in y], ar, height=h, color="#257de0", label="Darija in Arabic script", zorder=3)
    ax.barh([i - h / 2 - 0.01 for i in y], lat, height=h, color="#f47230", label="Darija in Latin letters (Arabizi)", zorder=3)
    for i, (a, l) in enumerate(zip(ar, lat)):
        ax.text(a + 0.04, i + h / 2 + 0.01, f"{a:.2f}x", va="center", fontsize=8, color=ink)
        ax.text(l + 0.04, i - h / 2 - 0.01, f"{l:.2f}x", va="center", fontsize=8, color=ink)
    ax.axvline(1.0, color=ink2, lw=1, ls="--", zorder=2)
    ax.text(1.02, len(names) - 0.4, "same as English", color=ink2, fontsize=8)
    ax.set_yticks(list(y))
    ax.set_yticklabels(names, color=ink, fontsize=9)
    ax.tick_params(axis="x", colors=ink2, labelsize=9)
    ax.tick_params(length=0)
    ax.set_xlim(0, 4.0)
    ax.set_xlabel("Tokens for the same sentences, relative to English", color=ink2, fontsize=10)
    ax.grid(axis="x", color=grid, lw=0.8, zorder=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("The Darija tokenizer tax: 48,818 DODa sentences", color=ink, fontsize=12, loc="left", pad=12)
    ax.legend(frameon=False, fontsize=9, labelcolor=ink, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "results", "tokenizer_tax.png"), facecolor="white")


if __name__ == "__main__":
    main()
