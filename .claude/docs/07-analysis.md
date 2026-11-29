# 07 — Analysis (`src/baseball_gnn/analysis.py`)

## Index
- 07.1 `get_batter_embeddings(model, graph, device)`
- 07.2 `feature_embd_analysis(model, graph, device, out_dir=None)`
- 07.3 `permutation_importance(model, graph, device)`
- 07.4 `get_batter_feature_names(path, season, features=None)`

---

## 07.1 `get_batter_embeddings(model, graph, device)`

Decorated with `@torch.no_grad()`. Runs `model(graph)` and takes `x_dict["batter"]` (the batter
states after the second conv layer).

**Returns:** `(emb: np.ndarray[n_masked, hidden], mask: np.ndarray[num_batters] bool)`, with
embeddings for masked batters only.

## 07.2 `feature_embd_analysis(model, graph, device, out_dir=None)`

Fits 2-component PCA on (a) the learned batter embeddings from 07.1 and (b) the masked rows of
`graph["batter"].x` (raw scaled features). It plots both, colored by `graph["batter"].y`
(next-season OBP), using `visualization.plot_pca` [08.4].

| Arg | Meaning |
|---|---|
| `out_dir` | `Path` or `None`. If set, saves `pca_embeddings.png` and `pca_raw_features.png` there. |

**Returns:** `(emb_fig, raw_fig)` as matplotlib `Figure`s. It doesn't call `plt.show()`.

## 07.3 `permutation_importance(model, graph, device)`

Decorated with `@torch.no_grad()`. Computes a baseline masked MSE, then for each batter feature
column `j` shuffles that column across **all** batter rows (`torch.randperm`), recomputes the
masked MSE, and restores the column.

**Returns:** `np.ndarray[F]` (F = batter feature width, 78 by default) of `mse_permuted - mse_baseline`. Higher means the model relies on
the feature more; values near 0 or below mean it is unused or noise. One permutation per feature,
so results are noisy. The randomness is covered by `set_seed` [06.1].

**Side effects:** moves `graph` to `device`. It temporarily modifies `graph["batter"].x` in place
and restores it afterwards.

## 07.4 `get_batter_feature_names(path, season, features=None)`

Thin wrapper around `hetero_dataset.batter_feature_names` [04.11].

**Returns:** `list[str]`, the feature names in the same order as `batter.x` columns for the given
feature options (e.g. `HR/PA` instead of `HR` with per-PA rates). Use this to label the output of
07.3. Raises `RuntimeError` if no batting file matches the season.
