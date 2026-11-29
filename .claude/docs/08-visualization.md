# 08 — Visualization (`src/baseball_gnn/visualization.py`)

## Index
- 08.1 Palette, style, and conventions
- 08.2 `plot_loss_curves(train_losses, val_losses, baseline_mse=None, best_epoch=None, path=None)`
- 08.3 `plot_pred_vs_true(y_true, y_pred, baseline_mse=None, title=..., path=None)`
- 08.4 `plot_pca(points_2d, values, title, xlabel="PC1", ylabel="PC2", colorbar_label="Next-season OBP", path=None)`
- 08.5 `plot_feature_importance(importances, feature_names, top_n=20, path=None)`
- 08.6 `plot_explained_variance(explained, cumulative, path=None)`
- 08.7 `plot_signed_bars(values, labels, title, xlabel, sort=True, highlight=None, highlight_label=None, reference=None, path=None)`
- 08.8 `plot_pc_loadings(loadings, pcs, r_values, top_n=10, path=None)`

---

## 08.1 Palette, style, and conventions

**Conventions for every plot function:**
- Returns a `matplotlib.figure.Figure`.
- If `path` is given, creates parent directories and saves (150 dpi, tight bbox). `_finish(fig, path)` does this.
- Never calls `plt.show()`. The caller decides (the training script has a `--show` flag).
- Styling is applied with `plt.rc_context(STYLE)`, so global matplotlib settings are untouched.

**Constants** (light mode, from a colorblind-validated reference palette):

| Name | Hex | Use |
|---|---|---|
| `SERIES_1` | `#257de0` (blue) | train line, single-series marks |
| `SERIES_2` | `#f47230` (orange) | validation line |
| `INK_PRIMARY` | `#191919` | titles, direct labels |
| `INK_SECONDARY` | `#666666` | axis labels, ticks, reference lines |
| `GRID` | `#e7e7e7` | gridlines |
| `AXIS` | `#c2c2c2` | spines, zero line |
| `SURFACE` | `#ffffff` | background, marker edge ring |
| `NEGATIVE` | `#ec4647` (red) | negative pole for signed values (blue is positive) |
| `MUTED` | `#9dc8f7` (light blue) | de-emphasized bars (e.g. not significant) |
| `SEQUENTIAL` | colormap, light blue `#cce3fd` → dark blue `#0e3d7e` | continuous values (OBP) |

`STYLE` is the rc dict: left-aligned semibold titles, no top/right spines, light grid below data,
frameless legends, and Segoe UI (falling back to DejaVu Sans).

Rules: use blue then orange in that fixed order for series, never a rainbow colormap, and give
every multi-series chart a legend plus direct labels.

## 08.2 `plot_loss_curves(train_losses, val_losses, baseline_mse=None, best_epoch=None, path=None)`

| Arg | Type | Meaning |
|---|---|---|
| `train_losses`, `val_losses` | sequence of float, same length | one value per epoch |
| `baseline_mse` | float or None | drawn as a dashed horizontal reference |
| `best_epoch` | int or None | 1-based epoch kept by early stopping, drawn as a dotted vertical line |

Log-scale y axis. Each line's end is labeled `"<name> <final loss>"`, and the x-limit is padded
15% to make room for those labels.

## 08.3 `plot_pred_vs_true(y_true, y_pred, baseline_mse=None, title="Predicted vs true batter OBP", path=None)`

Scatter with a dashed y = x line. Axes are square and fit the data range plus 5% padding. A
corner annotation shows `n`, the model MSE, and the baseline MSE if given.

## 08.4 `plot_pca(points_2d, values, title, xlabel="PC1", ylabel="PC2", colorbar_label="Next-season OBP", path=None)`

| Arg | Type | Meaning |
|---|---|---|
| `points_2d` | `np.ndarray[n, 2]` | e.g. PCA output |
| `values` | array `[n]` | color value per point, on the `SEQUENTIAL` colormap with a colorbar |

## 08.5 `plot_feature_importance(importances, feature_names, top_n=20, path=None)`

Horizontal bars of the `top_n` largest importances, with the largest at the top and a zero line.
`feature_names[i]` labels `importances[i]`. Use `get_batter_feature_names` [07.4].

## 08.6 `plot_explained_variance(explained, cumulative, path=None)`

Bars show each PC's share of variance and an orange line shows the cumulative share. Both use one
0–100% axis; it is not a dual-axis chart. Dashed reference lines mark 80% and 90%, and the legend
entry for the cumulative line states its final value.

## 08.7 `plot_signed_bars(values, labels, title, xlabel, sort=True, highlight=None, highlight_label=None, reference=None, path=None)`

Horizontal bars, with the first item at the top.

| Arg | Meaning |
|---|---|
| `sort` | if True, order by |value| descending; if False, keep the given order |
| `highlight` | optional bool array. When given, bar colors mean highlighted (blue) vs. not (light blue), labeled `highlight_label` / `"not " + highlight_label` |
| `reference` | optional `(value, label)` that draws a dashed vertical line |

Without `highlight`, colors encode sign: blue is positive, red is negative. Bar direction also
shows the sign, so color is never the only cue. The legend sits below the axes so it never covers
bars.

## 08.8 `plot_pc_loadings(loadings, pcs, r_values, top_n=10, path=None)`

Small multiples, one panel per PC in `pcs`. Each panel shows the `top_n` features by |loading| and
is titled with that PC's r with the target. All panels share the same x-limits. `loadings` is a
DataFrame `[features, PCs]`.
