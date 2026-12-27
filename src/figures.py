"""The charts in the notebook and the README."""
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"
GREY, INK, SOFT_INK, GRID = "#a3a3a3", "#191919", "#666666", "#e7e7e7"
DOT = dict(markersize=9, markeredgecolor="white", markeredgewidth=1.5, linestyle="none")
ALONG_DIAGONAL = dict(rotation=45, rotation_mode="anchor", transform_rotates_text=True)

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 10.5, "text.color": INK, "axes.labelcolor": SOFT_INK,
    "axes.edgecolor": "#c2c2c2", "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True, "axes.titlelocation": "left", "axes.titlesize": 13, "axes.titleweight": "bold",
    "axes.titlepad": 14, "grid.color": GRID, "grid.linewidth": 0.8, "xtick.color": SOFT_INK, "ytick.color": SOFT_INK,
    "xtick.major.size": 0, "ytick.major.size": 0, "lines.linewidth": 2, "lines.solid_capstyle": "round",
    "legend.frameon": False, "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": "white",
})


def approaches(placement, recommended):
    """How close every approach comes to the best possible score. `placement`: artifacts/placement.csv"""
    best = placement["fresh_auc"].max()
    table = placement[placement["fresh_auc"] < best].sort_values("fresh_auc").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8.6, 5.5))
    ax.axvline(best, color=SOFT_INK, linewidth=1.5, linestyle=(0, (4, 2.7)))
    ax.text(best - 0.0003, len(table) - 0.35, f"Best possible: {best:.4f}", ha="right", va="bottom", color=SOFT_INK)
    groups = {
        "Recommended": (BLUE, table["approach"] == recommended),
        "Used in the course project": (ORANGE, table["course_project"]),
        "Other approaches tried": (GREY, ~table["course_project"] & (table["approach"] != recommended)),
    }
    ax.hlines(table.index, table["fresh_auc"], best, color=GRID, linewidth=2)
    for label, (color, rows) in groups.items():
        ax.plot(table["fresh_auc"][rows], table.index[rows], "o", color=color, label=label, **DOT)
    ax.set_yticks(table.index, table["approach"], color=INK)
    ax.set_xlabel("AUC on 300,000 fresh students made with the recipe (0.5 is guessing)")
    ax.set_title("Nothing beats plain logistic regression")
    ax.grid(axis="x")
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.6, len(table) + 0.3)
    ax.legend(loc="lower center", bbox_to_anchor=(0.35, -0.24), ncols=3, handletextpad=0.2, columnspacing=1.4)
    return fig


def percentages(models, truth):
    """Does "70% chance" mean 70%? `models`: name -> chances, `truth`: the true chances of the same students."""
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    ax.plot([0, 1], [0, 1], color=SOFT_INK, linewidth=1.5, linestyle=(0, (4, 2.7)))
    ax.text(0.14, 0.155, "Honest percentages", color=SOFT_INK, va="bottom", **ALONG_DIAGONAL)
    for (name, chance), color in zip(models.items(), (BLUE, ORANGE, GREEN)):
        groups = np.array_split(np.argsort(chance), 20)
        ax.plot([chance[g].mean() for g in groups], [truth[g].mean() for g in groups], color=color, label=name)
    ax.set(xlim=(0.1, 1), ylim=(0.1, 1), xlabel="Chance of being placed, according to the model", ylabel="True chance")
    ax.set_title("Class weights and SMOTE spoil the percentages")
    ax.xaxis.set_major_formatter("{x:.0%}")
    ax.yaxis.set_major_formatter("{x:.0%}")
    ax.grid()
    ax.legend(loc="lower right")
    return fig


def calls(risk, truth, others):
    """How many unplaced students a number of calls reaches. `others`: name -> (share called, share reached)."""
    unplaced = 1 - truth
    share_called = np.linspace(0, 1, 101)
    reached = np.interp(share_called, np.arange(1, len(risk) + 1) / len(risk),
                        np.cumsum(unplaced[np.argsort(-risk)]) / unplaced.sum())
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ax.plot([0, 1], [0, 1], color=SOFT_INK, linewidth=1.5, linestyle=(0, (4, 2.7)))
    ax.text(0.62, 0.595, "Calling at random", color=SOFT_INK, va="top", **ALONG_DIAGONAL)
    ax.plot(share_called, reached, color=BLUE, label="Recommended: riskiest first")
    ax.plot([x for x, _ in others.values()], [y for _, y in others.values()], "o", color=ORANGE,
            label="Course project, at its cutoffs", **DOT)
    for name, (x, y) in others.items():
        ax.annotate(name, (x, y), xytext=(-8, 6), textcoords="offset points", ha="right", color=SOFT_INK)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Share of all students called", ylabel="Share of unplaced students reached")
    ax.set_title("One model covers every cutoff")
    ax.xaxis.set_major_formatter("{x:.0%}")
    ax.yaxis.set_major_formatter("{x:.0%}")
    ax.grid()
    ax.legend(loc="lower right")
    return fig


def small_data(table):
    """How the models do with fewer past students to learn from. `table`: artifacts/small_data.csv"""
    colors = {"Points score, no training": INK, "Logistic regression, tuned penalty": BLUE,
              "Logistic regression, default penalty": "#92bef0", "Boosted trees, tuned": GREEN, "Random forest, tuned": ORANGE}
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    for column, label in (("same_chance_for_all_log_loss", "Same chance for everyone"),
                          ("best_possible_log_loss", "Best possible")):
        value = table[column].iloc[0]
        ax.axhline(value, color=SOFT_INK, linewidth=1.5, linestyle=(0, (4, 2.7)))
        ax.text(10_000, value - 0.0007, f"{label}: {value:.3f}", ha="right", va="top", color=SOFT_INK)
    for name, color in colors.items():
        rows = table[table["approach"] == name]
        ax.plot(rows["students"], rows["log_loss"], "-o", color=color, label=name, markersize=7,
                markeredgecolor="white", markeredgewidth=1.5, zorder=3 if color == BLUE else 2)
    ax.set_xscale("log")
    sizes = sorted(table["students"].unique())
    ax.set_xticks(sizes, [f"{n:,}" for n in sizes])
    ax.minorticks_off()
    ax.set(xlabel="Past students to learn from", ylabel="Log loss on fresh students (lower is better)")
    ax.set_ylim(0.57, 0.66)  # the default penalty goes off the chart at 100 students
    ax.set_title("With very few students, simple points beat every model")
    ax.grid(axis="y")
    ax.legend(loc="upper right", bbox_to_anchor=(1, 0.99))
    return fig
