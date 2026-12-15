"""Scientific figures for the evidence guide, derived from its frozen results."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

METHODS = ("empty", "ordinary", "replay", "structured", "companion", "predictor", "preview")
NAMES = ("No history", "Ordinary note", "Visual replay", "Competing explanations",
         "Companion note + replay", "VLM correction predictor", "Direct choice with previews")
FAMILIES = ("packing", "books", "material", "batch", "surface")
LABELS = ("Coffee → packing", "Shelf → desk", "Fabric → paper", "Jars → invitations", "Caddy → light")
COLORS = {"replay": "#006e64", "structured": "#b55232"}


def build(result, out):
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "#faf9f5", "axes.facecolor": "#faf9f5",
                         "savefig.facecolor": "#faf9f5"})
    cmap = LinearSegmentedColormap.from_list("matches", ["#f2e7df", "#c4ded3", "#006e64"])
    files = {}

    def save(fig, name):
        for ext in ("png", "pdf"):
            file = out / (name + "." + ext)
            fig.savefig(file, dpi=170, bbox_inches="tight")
        files[name] = out / (name + ".png")
        plt.close(fig)

    values, labels = [], []
    for m in METHODS:
        row, text = [], []
        for family in FAMILIES:
            tests = (result["packing"][m]["layout_vector"] if family == "packing"
                     else result["other_transfers"][family][m])
            row.append(sum(tests) / len(tests))
            text.append(f"{sum(tests)} / {len(tests)}")
        values.append(row)
        labels.append(text)
    fig, ax = plt.subplots(figsize=(12, 5.3), layout="constrained")
    ax.imshow(values, vmin=0, vmax=1, cmap=cmap, aspect="auto")
    ax.set(xticks=range(5), xticklabels=LABELS, yticks=range(7), yticklabels=NAMES)
    ax.tick_params(length=0, pad=10)
    ax.xaxis.tick_top()
    for i, row in enumerate(values):
        for j, val in enumerate(row):
            ax.text(j, i, labels[i][j], ha="center", va="center",
                    color="white" if val > .75 else "#182d2d", fontsize=13, weight="bold")
    ax.set_title("Original teaching histories · after three visits", pad=48, loc="left", weight="bold")
    fig.supxlabel("Each cell counts layouts where BOTH people received their own preferred outcome. Darker = more matches.",
                  fontsize=10)
    save(fig, "method-comparison")

    fig, ax = plt.subplots(figsize=(12, 5.3), layout="constrained")
    for i, m in enumerate(METHODS):
        original = 0 if m == "empty" else result["new_histories"][m]["on_same_layouts"]["original"]
        fresh = 0 if m == "empty" else result["new_histories"][m]["pairs"]
        ax.plot([original, fresh], [i, i], color="#a6bab4", linewidth=2)
        ax.scatter(original, i, color="#006e64", s=95, marker="o", zorder=3,
                   label="Original footage · same eight layouts" if i == 0 else None)
        ax.scatter(fresh, i, color="#b55232", s=75, marker="D", zorder=4,
                   label="Fresh footage · four histories × two layouts" if i == 0 else None)
        ax.text(original+.13, i-.17, f"{original}/8", color="#006e64", fontsize=10)
        ax.text(fresh+.13, i+.24, f"{fresh}/8", color="#9a3c20", fontsize=10)
    ax.set(yticks=range(7), yticklabels=NAMES, xticks=range(9), xlim=(-.4, 8.7),
           xlabel="Packing layouts where both people got their preferred item protected")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=.2)
    ax.set_title("Does the result survive newly recorded teaching visits?", loc="left", weight="bold", pad=18)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.17), frameon=False, ncols=2, fontsize=10)
    save(fig, "fresh-history-comparison")

    fig, ax = plt.subplots(figsize=(12, 4.3), layout="constrained")
    blocks = [[0]*4 if m == "empty" else [sum(b) for b in result["new_histories"][m]["blocks"]]
              for m in METHODS]
    ax.imshow(blocks, vmin=0, vmax=2, cmap=cmap, aspect="auto")
    ax.set(xticks=range(4), xticklabels=[f"Teaching history {i}" for i in range(1, 5)],
           yticks=range(7), yticklabels=NAMES)
    ax.tick_params(length=0, pad=9)
    ax.xaxis.tick_top()
    for i, row in enumerate(blocks):
        for j, n in enumerate(row):
            ax.text(j, i, f"{n}/2", ha="center", va="center",
                    color="white" if n == 2 else "#182d2d", fontsize=12)
    ax.set_title("Fresh packing footage · which histories worked?", loc="left", weight="bold", pad=42)
    fig.supxlabel("Two packing layouts per recorded history. These are four histories of scripted profiles A and B.",
                  fontsize=10)
    save(fig, "history-blocks")

    for family in FAMILIES:
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4), layout="constrained", sharey=True)
        for ax, branch, title in zip(axes, ("du", "ud"),
                                    ("Different responses on visit 2", "Different responses on visit 3")):
            for method in ("replay", "structured"):
                suffixes = ("first", branch[0], branch)
                rows = [next(b for b in result["branches"] if b["family"] == family
                             and b["method"] == method and b["branch"] == suffix)["pairs"]
                        for suffix in suffixes]
                y = [sum(v)/len(v) for v in rows]
                ax.plot((1, 2, 3), y, color=COLORS[method], marker="o",
                        linestyle="-" if method == "replay" else "--", linewidth=2,
                        label="Visual replay" if method == "replay" else "Competing explanations")
                for x, v, rate in zip((1, 2, 3), rows, y):
                    offset = 11 if method == "replay" else -17
                    ax.annotate(f"{sum(v)}/{len(v)}", (x, rate),
                                xytext=(0, offset), textcoords="offset points",
                                ha="center", color=COLORS[method], fontsize=10)
            ax.set(xticks=(1,2,3), xlim=(.75,3.25), ylim=(-.15,1.18),
                   yticks=(0,.5,1), yticklabels=("0%","50%","100%"),
                   xlabel="Earlier teaching visits available to a fresh controller")
            ax.set_title(title, fontsize=12, loc="left", pad=12)
            ax.grid(alpha=.2)
        axes[0].set_ylabel("Layouts satisfying both people")
        axes[1].legend(loc="lower right", frameon=False, fontsize=9)
        fig.suptitle(LABELS[FAMILIES.index(family)]+" · transfer after each teaching visit",
                     fontsize=14, weight="bold")
        save(fig, "learning-"+family)

    fig, axes = plt.subplots(1, 2, figsize=(11.5,4), layout="constrained", sharey=True)
    for ax, method in zip(axes, ("replay","structured")):
        for policy, style, color in (("active","-","#006e64"),("routine","--","#b55232")):
            curves=[v["rates"] for v in result["acquisition"] if v["method"]==method and v["policy"]==policy]
            rates=np.mean(curves, axis=0)
            ax.plot((1,2,3),rates,marker="o",linestyle=style,color=color,
                    label="Astra chooses the next encounter" if policy=="active" else "Balanced routine")
        ax.set(xticks=(1,2,3),ylim=(-.05,1.05),yticks=(0,.25,.5,.75,1),
               yticklabels=("0%","25%","50%","75%","100%"),xlabel="Teaching visits available")
        ax.set_title("Visual replay" if method=="replay" else "Competing explanations",loc="left")
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Paired success · equal weight per activity")
    axes[1].legend(loc="upper left",frameon=False,fontsize=9)
    fig.suptitle("Does choosing the next encounter help transfer earlier?",weight="bold",fontsize=14)
    save(fig,"encounter-choice")
    (out/"figure-values.json").write_text(json.dumps({
        "method_order": list(METHODS), "family_order": list(FAMILIES),
        "original_paired_rates": values, "original_paired_counts": labels,
        "fresh_history_paired_counts_by_block": blocks,
        "source": "reports/encounter-transfer/results.json"
    },indent=2)+"\n")
    return files
