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


def plot_loss_curves(train_losses, val_losses, baseline_mse=None, path=None):
    """Train and validation MSE per epoch, with the predict-the-mean baseline for reference."""
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        epochs = np.arange(1, len(train_losses) + 1)

        ax.plot(epochs, train_losses, color=SERIES_1, linewidth=2, label="Train")
        ax.plot(epochs, val_losses, color=SERIES_2, linewidth=2, label="Validation")
        # Direct labels at line ends
        for losses, color, name in [(train_losses, SERIES_1, "Train"), (val_losses, SERIES_2, "Validation")]:
            ax.annotate(f"{name} {losses[-1]:.4f}", xy=(epochs[-1], losses[-1]),
                        xytext=(6, 0), textcoords="offset points", va="center",
                        color=INK_PRIMARY, fontsize=9)
            ax.plot(epochs[-1], losses[-1], "o", color=color, markersize=5,
                    markeredgecolor=SURFACE, markeredgewidth=1.5)

        if baseline_mse is not None:
            ax.axhline(baseline_mse, color=INK_SECONDARY, linestyle="--", linewidth=1,
                       label=f"Baseline (predict mean) {baseline_mse:.4f}")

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
