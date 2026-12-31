"""Draws the README charts from the files in results/."""
import glob
import json

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, AQUA, INK, SOFT, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6"
NAMES = {"simple_rnn": "Original RNN", "gru": "GRU", "lstm": "LSTM", "bigru": "Bidirectional GRU", "baseline": "Word counts"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK, "axes.labelcolor": SOFT,
                     "xtick.color": SOFT, "ytick.color": SOFT, "axes.edgecolor": GRID, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True})


def save(fig, name):
    fig.savefig(f"docs/{name}.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def training(chosen):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, name in zip(axes, ("simple_rnn", chosen)):
        runs = [json.load(open(p)) for p in sorted(glob.glob(f"results/history_{name}_s*.json"))]
        for key, color, label in (("accuracy", BLUE, "Training"), ("val_accuracy", ORANGE, "Validation")):
            for i, run in enumerate(runs):
                ax.plot(range(1, len(run[key]) + 1), np.array(run[key]) * 100, color=color, lw=2, alpha=.75,
                        marker="o", ms=4, label=label if i == 0 else None)
        ax.set_title(f"{NAMES[name]} ({len(runs)} runs)", loc="left", fontsize=12)
        ax.set_xlabel("Epoch")
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Accuracy (%)")
    axes[1].legend(frameon=False, loc="lower right")
    save(fig, "training")


def comparison(results):
    rows = [("Word counts", [results["baseline_test_accuracy"]])]
    rows += [(NAMES[n], [r["test_best_epoch"] for r in results["networks"][n].values()]) for n in ("bigru", "gru", "lstm")]
    rows += [("Original RNN", [r["test_last_epoch"] for r in results["networks"]["simple_rnn"].values()])]
    rows.sort(key=lambda r: np.mean(r[1]))
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for i, (_, scores) in enumerate(rows):
        scores = np.array(scores) * 100
        ax.plot([scores.min(), scores.max()], [i, i], color=BLUE, lw=2, alpha=.4)
        ax.plot(scores, [i] * len(scores), "o", color=BLUE, ms=8, mec="white", mew=1.5)
        ax.annotate(f"{scores.mean():.1f}%", (scores.max(), i), xytext=(10, 0), textcoords="offset points", va="center")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], color=INK)
    ax.set_xlabel("Test accuracy (%). One dot per training run, label shows the mean")
    ax.grid(axis="y", visible=False)
    ax.margins(x=.12, y=.15)
    save(fig, "results")


def stress(tests, chosen):
    groups = [("Was good", tests["negation"]["plain positive (was good)"]),
              ("Was bad", tests["negation"]["plain negative (was bad)"]),
              ("Was not good", tests["negation"]["negated positive (was not good)"]),
              ("Was not bad", tests["negation"]["negated negative (was not bad)"]),
              ("Sarcastic", tests["sarcasm"]["sarcastic"]), ("Said plainly", tests["sarcasm"]["said plainly"])]
    fig, ax = plt.subplots(figsize=(10, 4))
    for k, (model, color) in enumerate((("simple_rnn", BLUE), (chosen, ORANGE), ("baseline", AQUA))):
        at = np.arange(len(groups)) + (k - 1) * .27
        values = [g[model] * 100 for _, g in groups]
        ax.bar(at, values, .25, color=color, label=NAMES[model])
        for x, v in zip(at, values):
            ax.annotate(f"{v:.0f}", (x, v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)
    ax.set_xticks(range(len(groups)), [g[0] for g in groups], color=INK)
    ax.set_ylabel("Correct (%)")
    ax.set_ylim(0, 108)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, ncols=3, loc="lower left", bbox_to_anchor=(0, 1))
    save(fig, "stress")


if __name__ == "__main__":
    results = json.load(open("results/test_results.json"))
    training(results["chosen_network"])
    comparison(results)
    stress(json.load(open("results/stress_tests.json")), results["chosen_network"])
