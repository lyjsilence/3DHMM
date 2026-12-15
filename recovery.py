"""Align latent states and compare estimated transition probabilities with the DGP."""

import csv
from itertools import permutations, product

import numpy as np

from dgp import TRUTH
from model import STATES, TRANSITION


def align(params):
    """Choose the joint relabeling with the smallest squared error over all nine tables."""
    best_error = np.inf
    for i, s, v in product(*(permutations(range(n)) for n in STATES)):
        aligned = {
            "pi": params["pi"][list(i)],
            "F": params["F"][np.ix_(i, s)],
            "N": params["N"][np.ix_(s, v)],
            "Q": params["Q"][np.ix_(i, i)],
            "H": params["H"][np.ix_(s, i, s)],
            "M": params["M"][np.ix_(v, s, v)],
            "C": params["C"][list(i)],
            "E": params["E"][list(s)],
            "D": params["D"][list(v)],
        }
        error = sum(np.square(aligned[key] - truth).sum() for key, truth in TRUTH.items())
        if error < best_error:
            best_error = error
            best = aligned
    return {key: best[key] for key in TRANSITION}


def save_estimates(path, replications):
    with path.open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["replication", "parameter", "previous", "parent", "current", "estimate"])
        for rep, tables in replications:
            for key, table in tables.items():
                for index, value in np.ndenumerate(table):
                    parent = "" if key == "Q" else index[1]
                    writer.writerow([rep, key, index[0], parent, index[-1], value])


def mean_estimates(path):
    totals = {key: np.zeros_like(TRUTH[key]) for key in TRANSITION}
    counts = {key: np.zeros_like(TRUTH[key], dtype=int) for key in TRANSITION}
    with path.open(newline="") as file:
        for row in csv.DictReader(file):
            key = row["parameter"]
            cell = tuple(int(row[k]) for k in ("previous", "parent", "current") if row[k])
            totals[key][cell] += float(row["estimate"])
            counts[key][cell] += 1
    return {key: totals[key] / counts[key] for key in TRANSITION}


def panels(tables):
    yield tables["Q"]
    for key in ("H", "M"):
        yield from tables[key].transpose(1, 0, 2)


def plot_recovery(means, path):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    titles = [
        r"(a) $Q$",
        r"(b) $H$: $i_t$ = low",
        r"(c) $H$: $i_t$ = high",
        r"(d) $M$: $s_t$ = low",
        r"(e) $M$: $s_t$ = medium",
        r"(f) $M$: $s_t$ = high",
    ]
    cmap = LinearSegmentedColormap.from_list(
        "probability",
        ["#ffffe5", "#f5f8bc", "#d9eba7", "#a4cf89", "#6cab68", "#4a894b", "#30683d", "#20482f"],
    )
    fig = plt.figure(figsize=(12.3, 13))
    grid = fig.add_gridspec(
        5,
        3,
        left=0.13,
        right=0.91,
        bottom=0.015,
        top=0.945,
        height_ratios=[1, 1, 0.07, 1, 1],
        wspace=0.33,
        hspace=0.14,
    )
    for k, (truth, estimate) in enumerate(zip(panels(TRUTH), panels(means))):
        row, col = divmod(k, 3)
        labels = ["Low", "High"] if k == 0 else ["Low", "Medium", "High"]
        for j, matrix in enumerate((truth, estimate)):
            ax = fig.add_subplot(grid[3 * row + j, col])
            image = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=1)
            ax.set_yticks(range(len(labels)), labels)
            ax.set_xticks([])
            if j == 0:
                ax.set_title(titles[k], fontsize=14, pad=10)
                ax.set_xticks(range(len(labels)), labels)
                ax.xaxis.tick_top()
            ax.tick_params(length=0, labelsize=11)
            for boundary in np.arange(len(labels) - 1) + 0.5:
                ax.axhline(boundary, color="white", lw=1)
                ax.axvline(boundary, color="white", lw=1)
            for (y, x), value in np.ndenumerate(matrix):
                ax.text(
                    x,
                    y,
                    f"{value:.4f}",
                    ha="center",
                    va="center",
                    fontsize=13,
                    color="white" if value >= 0.7 else "black",
                )
            for spine in ax.spines.values():
                spine.set_color("0.35")
            if col == 0:
                fig.text(
                    0.032,
                    ax.get_position().y0 + ax.get_position().height / 2,
                    ("Ground truth", "Mean estimate")[j],
                    rotation=90,
                    ha="center",
                    va="center",
                    fontsize=14,
                )
    bar = fig.colorbar(image, cax=fig.add_axes([0.936, 0.31, 0.014, 0.32]))
    bar.set_label("Probability", fontsize=13)
    bar.ax.tick_params(labelsize=11)
    fig.savefig(path, dpi=180)
    plt.close(fig)
