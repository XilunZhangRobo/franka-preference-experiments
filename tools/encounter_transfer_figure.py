"""Plot the verified results.json with standalone Python, NumPy and Matplotlib."""

import json
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path("reports/encounter-transfer")


def main():
    data = json.loads((OUT / "results.json").read_text())
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(13, 5.5), layout="constrained", width_ratios=[1, 1.2]
    )
    palette = {"active": "#006d77", "routine": "#a34a28"}
    for method, style in (("replay", "-"), ("structured", "--")):
        for policy in ("active", "routine"):
            subset = [
                r for r in data["acquisition"] if r["method"] == method and r["policy"] == policy
            ]
            values = [100 * mean(r["rates"][i] for r in subset) for i in range(3)]
            left.plot(
                [1, 2, 3],
                values,
                marker="o",
                linestyle=style,
                linewidth=2,
                color=palette[policy],
                label=f"{'Replay' if method == 'replay' else 'Note'}, {policy}",
            )
    left.set(
        xticks=[1, 2, 3],
        ylim=(-4, 104),
        xlabel="Completed teaching visits",
        ylabel="Layouts satisfying both people (%)",
    )
    left.set_title("Transfer across five task families", loc="left", fontweight="bold")
    left.legend(loc="upper left", frameon=False, fontsize=9)
    methods = ["empty", "ordinary", "structured", "replay", "companion", "predictor", "preview"]
    names = [
        "No history",
        "Ordinary note",
        "Competing explanations",
        "Visual replay",
        "Companion + replay",
        "Correction predictor",
        "Direct preview choice",
    ]
    for i, m in enumerate(methods):
        n = data["packing"][m]["pairs"]
        right.scatter(
            100 * n / 12,
            i - 0.13,
            s=52,
            color="#006d77",
            label="Original teaching histories" if i == 0 else None,
        )
        right.annotate(
            f"{n}/12",
            (100 * n / 12, i - 0.13),
            xytext=(7, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
        )
        if m != "empty":
            n = data["new_histories"][m]["pairs"]
            right.scatter(
                100 * n / 8,
                i + 0.16,
                s=46,
                marker="D",
                color="#a34a28",
                label="Fresh teaching histories" if i == 1 else None,
            )
            right.annotate(
                f"{n}/8",
                (100 * n / 8, i + 0.16),
                xytext=(7, 0),
                textcoords="offset points",
                va="center",
                fontsize=8,
            )
    right.set(
        yticks=np.arange(len(methods)),
        yticklabels=names,
        xlim=(-5, 120),
        xticks=[0, 25, 50, 75, 100],
        xlabel="Packing layouts satisfying both people (%)",
    )
    right.invert_yaxis()
    right.set_title("Coffee service to packing", loc="left", fontweight="bold")
    right.legend(loc="lower center", bbox_to_anchor=(0.5, -0.25), frameon=False, fontsize=9, ncol=2)
    for ax in (left, right):
        ax.set_axisbelow(True)
        ax.grid(color="#dddddd", linewidth=0.7)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "paired-transfer.png", dpi=180)
    fig.savefig(OUT / "paired-transfer.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
