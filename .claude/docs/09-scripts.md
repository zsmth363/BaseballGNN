# 09 — Scripts and pipeline (`scripts/`)

## Index
- 09.1 End-to-end pipeline
- 09.2 `scripts/fetch_data.py`
- 09.3 `scripts/preprocess.py`
- 09.4 `scripts/train_season_obp.py`
- 09.5 Output files

---

## 09.1 End-to-end pipeline

```
fetch_data.py          pybaseball            -> data/{season}_{pitching,batting}_data.csv      [02]
(earlier, manual)      Statcast              -> data/{season}_pitch_data.csv                   [02.4]
preprocess.py          ID map + edges        -> data/gnn_data_long/*.csv  (writes disabled)    [03.1]
train_season_obp.py    graphs, train, plots  -> figures/*.png                                  [04]-[08]
```

In practice `data/gnn_data_long/` already exists, so only the training script is needed day to day.
Each script is a thin wrapper that imports from `baseball_gnn` and calls `main()`. They require the
editable install [01.3].

## 09.2 `scripts/fetch_data.py`

Calls `baseball_gnn.data.fetch.main()` [02.2]. No arguments.

## 09.3 `scripts/preprocess.py`

Calls `baseball_gnn.data.preprocessing.main()` [03.1]. No arguments. Currently writes nothing.

## 09.4 `scripts/train_season_obp.py`

**CLI arguments**

| Flag | Type | Default | Meaning |
|---|---|---|---|
| `--seed` | int | 42 | passed to `set_seed` [06.1] |
| `--out-dir` | Path | `FIGURES_DIR` | where figures are saved |
| `--show` | flag | off | also open the figures in windows |

**`main(args)` steps**
1. `set_seed(args.seed)`.
2. `load_all_data(GNN_DATA_DIR, TRAIN_SEASONS, VAL_SEASON, TEST_SEASON)` [04.2].
3. Baseline: mean of masked train targets. Validation baseline MSE = MSE of predicting that mean
   for masked validation batters. This is printed and used for comparison.
4. `scale_graph_features` [04.8].
5. `SeasonOBPModel(len(pmapping), len(bmapping), PITCHING_DIM, BATTING_DIM)` [05.2] with
   `Adam(lr=1e-4)`, on CUDA if available.
6. 149 epochs (`range(1, 150)`) of `train_one_epoch` + `eval_epoch`, printing one line per epoch:
   `Epoch NNN | Train x | Val y`.
7. Test predictions via `get_batter_predictions` [06.4]. The test baseline uses the same train mean.
8. Figures: `plot_loss_curves`, `plot_pred_vs_true`, `feature_embd_analysis` (2 PCA plots), and
   `permutation_importance` + `plot_feature_importance` on the test graph.
9. `plt.show()` if `--show`, then `plt.close("all")`.

The function `parse_args()` builds the argparse parser.

## 09.5 Output files (in `--out-dir`)

| File | From |
|---|---|
| `loss_curves.png` | [08.2] |
| `pred_vs_true_test.png` | [08.3] |
| `pca_embeddings.png`, `pca_raw_features.png` | [07.2] |
| `feature_importance.png` | [07.3] + [08.5] |
