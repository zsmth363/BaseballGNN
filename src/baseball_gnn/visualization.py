"""Plotting helpers. Each function returns a matplotlib Figure and, if `path` is given, saves it."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

# ---- Palette (light mode) ----
SERIES_1 = "#257de0"        # blue: train / single series
SERIES_2 = "#f47230"        # orange: validation
INK_PRIMARY = "#191919"
INK_SECONDARY = "#666666"   # axis ticks, labels, reference lines
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SURFACE = "#ffffff"
NEGATIVE = "#ec4647"        # red: negative pole for signed values (blue is the positive pole)
MUTED = "#9dc8f7"           # light blue: de-emphasized (e.g. not significant)

# Single-hue sequential ramp (light -> dark) for continuous values like OBP
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "obp_blue",
    ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"],
)

STYLE = {
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK_SECONDARY,
    "axes.titlecolor": INK_PRIMARY,
    "axes.titlesize": 12,
    "axes.titleweight": "semibold",
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": INK_SECONDARY,
    "ytick.color": INK_SECONDARY,
    "legend.frameon": False,
    "legend.labelcolor": INK_SECONDARY,
    "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
}


def _finish(fig, path):
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
    return fig


def plot_loss_curves(train_losses, val_losses, baseline_mse=None, best_epoch=None, path=None):
    """
    Train and validation MSE per epoch, with the predict-the-mean baseline for reference.
    `best_epoch` (1-based) marks the epoch whose weights were kept by early stopping.
    """
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        epochs = np.arange(1, len(train_losses) + 1)

        ax.plot(epochs, train_losses, color=SERIES_1, linewidth=2, label="Train")
        ax.plot(epochs, val_losses, color=SERIES_2, linewidth=2, label="Validation")
        # Direct labels at line ends; when the two end values are close (log scale), push the
        # labels apart vertically so they don't overlap
        close = abs(np.log10(train_losses[-1]) - np.log10(val_losses[-1])) < 0.08
        train_higher = train_losses[-1] >= val_losses[-1]
        for losses, color, name, higher in [(train_losses, SERIES_1, "Train", train_higher),
                                             (val_losses, SERIES_2, "Validation", not train_higher)]:
            dy = (6 if higher else -6) if close else 0
            ax.annotate(f"{name} {losses[-1]:.4f}", xy=(epochs[-1], losses[-1]),
                        xytext=(6, dy), textcoords="offset points", va="center",
                        color=INK_PRIMARY, fontsize=9)
            ax.plot(epochs[-1], losses[-1], "o", color=color, markersize=5,
                    markeredgecolor=SURFACE, markeredgewidth=1.5)

        if baseline_mse is not None:
            ax.axhline(baseline_mse, color=INK_SECONDARY, linestyle="--", linewidth=1,
                       label=f"Baseline (predict mean) {baseline_mse:.4f}")

        if best_epoch is not None:
            ax.axvline(best_epoch, color=INK_SECONDARY, linestyle=":", linewidth=1,
                       label=f"Best val epoch ({best_epoch}), weights kept")

        ax.set_yscale("log")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MSE (log scale)")
        ax.set_title("Training and validation loss")
        ax.set_xlim(1, epochs[-1] * 1.15)  # room for end labels
        ax.legend(loc="upper right")
        return _finish(fig, path)


def plot_pred_vs_true(y_true, y_pred, baseline_mse=None, title="Predicted vs true batter OBP", path=None):
    """Scatter of predicted vs true values with a y = x reference line. Axes fit the data."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    mse = float(((y_pred - y_true) ** 2).mean())

    lo = min(y_true.min(), y_pred.min())
    hi = max(y_true.max(), y_pred.max())
    pad = 0.05 * (hi - lo)
    lo, hi = lo - pad, hi + pad

    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.plot([lo, hi], [lo, hi], color=INK_SECONDARY, linestyle="--", linewidth=1, label="Perfect prediction")
        ax.scatter(y_true, y_pred, s=36, color=SERIES_1, alpha=0.75,
                   edgecolors=SURFACE, linewidths=1)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.set_xlabel("True OBP")
        ax.set_ylabel("Predicted OBP")
        ax.set_title(title)

        summary = f"n = {len(y_true)}   MSE = {mse:.4f}"
        if baseline_mse is not None:
            summary += f"   baseline MSE = {baseline_mse:.4f}"
        ax.text(0.02, 0.98, summary, transform=ax.transAxes, va="top",
                color=INK_SECONDARY, fontsize=9)
        ax.legend(loc="lower right")
        return _finish(fig, path)


def plot_pca(points_2d, values, title, xlabel="PC1", ylabel="PC2",
             colorbar_label="Next-season OBP", path=None):
    """2-D scatter (e.g. PCA output) colored by a continuous value on a single-hue ramp."""
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(7, 6))
        sc = ax.scatter(points_2d[:, 0], points_2d[:, 1], c=values, cmap=SEQUENTIAL,
                        s=40, edgecolors=INK_SECONDARY, linewidths=0.4)
        cbar = fig.colorbar(sc, ax=ax)
        cbar.set_label(colorbar_label, color=INK_SECONDARY)
        cbar.outline.set_visible(False)
        cbar.ax.tick_params(colors=INK_SECONDARY)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        return _finish(fig, path)


def plot_feature_importance(importances, feature_names, top_n=20, path=None):
    """Horizontal bars of the top-N permutation importances (increase in MSE when shuffled)."""
    importances = np.asarray(importances)
    order = np.argsort(importances)[::-1][:top_n][::-1]  # largest at the top

    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(8, 0.3 * len(order) + 1.2))
        ax.barh([feature_names[i] for i in order], importances[order],
                color=SERIES_1, height=0.7)
        ax.axvline(0, color=AXIS, linewidth=1)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Increase in MSE when feature is shuffled")
        ax.set_title(f"Top {len(order)} batter features by permutation importance")
        return _finish(fig, path)


def plot_explained_variance(explained, cumulative, path=None):
    """Bars: variance explained by each PC. Line: cumulative share. Both on the same 0-1 scale."""
    explained = np.asarray(explained)
    cumulative = np.asarray(cumulative)
    pcs = np.arange(1, len(explained) + 1)

    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.bar(pcs, explained, color=SERIES_1, width=0.7, label="Each component")
        ax.plot(pcs, cumulative, color=SERIES_2, linewidth=2, marker="o", markersize=5,
                markeredgecolor=SURFACE, markeredgewidth=1.5,
                label=f"Cumulative ({cumulative[-1]:.0%} after {pcs[-1]} PCs)")
        for level in (0.8, 0.9):
            ax.hlines(level, 0.3, pcs[-1] + 0.5, color=INK_SECONDARY, linestyle="--", linewidth=1)
            ax.annotate(f"{level:.0%}", xy=(pcs[-1] + 0.7, level), va="center", color=INK_SECONDARY, fontsize=9)
        ax.set_ylim(0, 1.05)
        ax.set_xlim(0.3, pcs[-1] + 1.4)
        ax.set_xticks(pcs)
        ax.grid(axis="x", visible=False)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.set_xlabel("Principal component")
        ax.set_ylabel("Share of feature variance")
        ax.set_title("Variance explained by principal components")
        ax.legend(loc="center right")
        return _finish(fig, path)


def plot_signed_bars(values, labels, title, xlabel, sort=True, highlight=None, highlight_label=None,
                     reference=None, path=None):
    """
    Horizontal bars of signed values (e.g. correlations), first item at the top.

    Colors: blue for positive, red for negative. If `highlight` (bool array) is given, colors
    instead mark highlighted (dark blue) vs. not (light blue). `reference=(value, label)` adds a
    dashed vertical line, e.g. a benchmark correlation.
    """
    values = np.asarray(values, dtype=float)
    labels = list(labels)
    if sort:
        order = np.argsort(-np.abs(values))
        values, labels = values[order], [labels[i] for i in order]
        if highlight is not None:
            highlight = np.asarray(highlight)[order]

    if highlight is not None:
        colors = [SERIES_1 if h else MUTED for h in highlight]
        legend = [(SERIES_1, highlight_label), (MUTED, "not " + highlight_label)]
    else:
        colors = [SERIES_1 if v >= 0 else NEGATIVE for v in values]
        legend = [(SERIES_1, "positive"), (NEGATIVE, "negative")]
        legend = [item for item in legend if item[0] in colors]

    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(8, 0.3 * len(values) + 1.4))
        y = np.arange(len(values))[::-1]
        ax.barh(y, values, color=colors, height=0.7)
        ax.set_yticks(y, labels)
        ax.axvline(0, color=AXIS, linewidth=1)
        if reference is not None:
            ax.axvline(reference[0], color=INK_SECONDARY, linestyle="--", linewidth=1)
            legend.append((None, reference[1]))
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel(xlabel)
        ax.set_title(title)

        handles = [plt.Line2D([], [], color=INK_SECONDARY, linestyle="--") if c is None
                   else plt.Rectangle((0, 0), 1, 1, color=c) for c, _ in legend]
        # Legend below the axes so it never covers bars
        ax.legend(handles, [l for _, l in legend], loc="upper left", bbox_to_anchor=(0, -0.09 - 0.6 / len(values)),
                  ncol=len(legend), borderaxespad=0)
        return _finish(fig, path)


def plot_pc_loadings(loadings, pcs, r_values, top_n=10, path=None):
    """
    Small multiples: for each PC in `pcs`, the `top_n` features with the largest |loading|.
    `loadings` is a DataFrame [features, PCs]; `r_values` gives each PC's correlation with the target.
    """
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(pcs), figsize=(4.2 * len(pcs), 0.32 * top_n + 1.6))
        axes = np.atleast_1d(axes)
        lim = max(loadings[pc].abs().max() for pc in pcs) * 1.1
        for ax, pc, r in zip(axes, pcs, r_values):
            col = loadings[pc]
            top = col.reindex(col.abs().sort_values(ascending=False).index)[:top_n]
            y = np.arange(len(top))[::-1]
            ax.barh(y, top.values, color=[SERIES_1 if v >= 0 else NEGATIVE for v in top.values], height=0.7)
            ax.set_yticks(y, top.index)
            ax.axvline(0, color=AXIS, linewidth=1)
            ax.set_xlim(-lim, lim)
            ax.grid(axis="y", visible=False)
            ax.tick_params(axis="y", length=0)
            ax.set_title(f"{pc}  (r = {r:.2f} with OBP)", fontsize=11)
            ax.set_xlabel("Loading")
        handles = [plt.Rectangle((0, 0), 1, 1, color=SERIES_1), plt.Rectangle((0, 0), 1, 1, color=NEGATIVE)]
        fig.legend(handles, ["higher value → higher OBP along this PC", "higher value → lower OBP along this PC"],
                   loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.04))
        fig.suptitle("Top feature loadings on the PCs most correlated with next-season OBP",
                     x=0.01, ha="left", fontweight="semibold", color=INK_PRIMARY)
        fig.tight_layout()
        return _finish(fig, path)
