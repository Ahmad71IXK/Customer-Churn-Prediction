import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".mpl"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import roc_curve

from preprocessing import results

folder = results / "graphs"
folder.mkdir(exist_ok=True)
ink, teal, amber, muted = "#172627", "#087666", "#ba5b2e", "#536963"
sns.set_theme(style="whitegrid", font="DejaVu Sans", font_scale=0.91)
plt.rcParams.update({"axes.edgecolor": "#c3d1cb", "grid.color": "#e5ece9",
                     "text.color": ink, "axes.labelcolor": ink, "axes.titleweight": "bold"})


def save(name):
    plt.tight_layout(pad=0.65)
    plt.savefig(folder / name, dpi=195, facecolor="white")
    plt.close()


def inputPlot():
    data = pd.read_csv(results / "inputs.csv")
    fig, ax = plt.subplots(figsize=(8.5, 3.0))
    x = np.arange(4)
    for name, offset, color in [("KNN", -0.17, teal), ("SVM", 0.17, ink)]:
        rows = data[data.model == name]
        bars = ax.bar(x + offset, rows.f1, width=0.32, color=color, label=name)
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=10)
    ax.set_xticks(x, ["Raw 10", "Scaled 10", "PCA (8)", "Scaled 13"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Mean validation F1")
    ax.legend(ncol=2, loc="upper left", frameon=False)
    ax.grid(axis="x", visible=False)
    sns.despine()
    save("inputComparison.png")


def depthPlot():
    runs = pd.read_csv(results / "experiments.csv")
    tree = runs[runs.model == "Decision Tree"]
    depth = [x.split(": ")[1][:-1].replace("None", "No limit") for x in tree.parameters]
    fig, ax = plt.subplots(figsize=(8.5, 3.1))
    ax.plot(depth, tree.trainAuc, "o--", color=ink, label="Training")
    ax.plot(depth, tree.validAuc, "o-", lw=2.7, color=teal, label="Validation")
    ax.set(ylabel="Mean ROC-AUC", xlabel="Maximum tree depth", ylim=(0.65, 1.03))
    ax.legend(frameon=False, loc="lower right", ncol=2)
    ax.grid(axis="x", visible=False)
    sns.despine()
    save("depth.png")


def rocPlot():
    scores = pd.read_csv(results / "testScores.csv")
    fig, ax = plt.subplots(figsize=(8.5, 3.5))
    ax.plot([0, 1], [0, 1], "--", color="#acbbb6", lw=1.2)
    for name, color in zip(scores.columns[3:], [ink, "#a0764d", "#6386ad", teal, "#a4567b", amber]):
        falseRate, trueRate, _ = roc_curve(scores.actual, scores[name])
        ax.plot(falseRate, trueRate, color=color, label=name, lw=2.5 if name == "Random Forest" else 1.5)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", xlim=(-0.01, 1), ylim=(0, 1.03))
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    sns.despine()
    save("roc.png")


def matrices():
    rows = pd.read_csv(results / "test.csv")
    fig, axes = plt.subplots(2, 4, figsize=(12.5, 5.6))
    for ax, row in zip(axes.flat, rows.itertuples()):
        matrix = [[row.tn, row.fp], [row.fn, row.tp]]
        sns.heatmap(matrix, annot=True, fmt="d", cmap=sns.light_palette(teal, as_cmap=True),
                    vmin=0, vmax=550, cbar=False, xticklabels=["Stay", "Leave"],
                    yticklabels=["Stay", "Leave"], ax=ax)
        ax.set(title=row.model, xlabel="Predicted", ylabel="Actual")
        ax.tick_params(axis="y", rotation=0)
    axes.flat[-1].axis("off")
    save("matrices.png")


if __name__ == "__main__":
    inputPlot()
    depthPlot()
    rocPlot()
    matrices()
