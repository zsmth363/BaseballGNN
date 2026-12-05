# 12 — Evaluation: reference models and significance tests

## Index
- 12.1 Purpose
- 12.2 `reference_table(seasons, features=None, path=GNN_DATA_DIR)`
- 12.3 `fit_reference_models(train_seasons, features=None, clip_z=0.0, path=GNN_DATA_DIR)`
- 12.4 `reference_predictions(refs, season, features=None, path=GNN_DATA_DIR)`
- 12.5 `paired_bootstrap(model_err, ref_err, n_boot=10000, ci=0.95, seed=0, strata=None)`
- 12.6 How the pipeline uses it
- 12.7 Reading the results
- 12.8 `ridge_node_base(refs, season, bmapping, features=None, path=GNN_DATA_DIR)` (residual models)
- 12.9 Rolling-origin evaluation (`pipeline.rolling`, `rolling_compare`)

---

## 12.1 Purpose

`src/baseball_gnn/evaluation.py` answers "is the GNN actually better than a simple model?". It has
two non-graph **reference models**, both fit on the same labeled training batter-seasons as the GNN
(`pipeline.label_seasons(cfg)` [09.6]):

| Name | Model | Inputs |
|---|---|---|
| `linear` | `LinearRegression` | current-season OBP only |
| `ridge` | `RidgeCV(alphas=RIDGE_ALPHAS)` (`np.logspace(-3, 4, 30)`, leave-one-out CV picks alpha) | every batter input feature the run uses, built with `batter_feature_frame(df, cfg.features)` [04.11], standardized on the training rows and clipped to `±clip_z` like the GNN inputs [04.8] |

If the GNN beats `linear` but not `ridge`, the gain comes from the batter features, not the graph.
The module also has a **paired bootstrap** [12.5], which shows whether a difference is bigger than
what the choice of test batters (and seeds) could produce by chance.

`REFERENCES = ("linear", "ridge")` is the order used in every metric and table.

## 12.2 `reference_table(seasons, features=None, path=GNN_DATA_DIR)`

Pairs each batter's season-*s* row with their season-*s+1* OBP (inner join on `ID`, so only
batters present in both seasons). This is the same set of batters as the graph mask [04.5].

**Args:** `seasons`: feature seasons (str or int). `features`: a `FeatureConfig`-like object.
`path`: directory of preprocessed batting CSVs.

**Returns:** DataFrame with columns `ID`, `season`, `current_obp`, one column per batter feature
prefixed `f:` (e.g. `f:BB/PA`), and `target`. The prefixed feature names are in
`.attrs["feature_columns"]`.

## 12.3 `fit_reference_models(train_seasons, features=None, clip_z=0.0, path=GNN_DATA_DIR)`

Fits both references on `reference_table(train_seasons, features)`.

**Returns:** dict with `linear` (fitted `LinearRegression`), `ridge` (fitted `RidgeCV`; chosen alpha
in `.alpha_`), `scaler` (`StandardScaler` for the ridge inputs), `clip_z`, `feature_columns`.

## 12.4 `reference_predictions(refs, season, features=None, path=GNN_DATA_DIR)`

**Returns:** DataFrame `ID`, `target`, `linear`, `ridge` for every batter in `season` with a
target in `season + 1`.

## 12.5 `paired_bootstrap(model_err, ref_err, n_boot=10000, ci=0.95, seed=0, strata=None)`

Bootstrap confidence interval for `mean(model squared error) - mean(reference squared error)`.

**Args:**
- `model_err`: squared errors, shape `[n_batters]` for one run, or `[n_seeds, n_batters]` for
  several seeds of one variant (rows in the same batter order).
- `ref_err`: reference squared errors, shape `[n_batters]`. The references are deterministic, so
  they have no seed axis.
- `n_boot`, `ci`: replicates and confidence level. `seed`: RNG seed, so reports repeat exactly.
- `strata`: optional label per batter (the test season when pooling folds). Batters are then resampled
  **within** each stratum, so every replicate keeps each season's size [12.9].

Each replicate resamples batters with replacement and, for 2-D input, seeds with replacement. The
same batters are used for model and reference, so the comparison is **paired**. Resampling seeds
puts training randomness into the interval too.

**Returns:** `{"diff", "ci_low", "ci_high", "p_better"}`. `diff` is the observed mean difference;
negative = model better. `p_better` is the share of replicates with `diff < 0`.

## 12.6 How the pipeline uses it

- `pipeline.test` [09.5] fits the references, builds a per-batter table for val and test with
  `pipeline.prediction_table` [09.6] (GNN plus references, joined on `ID`; it raises `RuntimeError`
  if the graph's batters and the reference batters differ), saves `predictions_{val,test}.csv`,
  and runs a **single-run** bootstrap for each reference.
- `pipeline.compare` [09.8] groups seeds of one variant, stacks their `predictions_test.csv`
  squared errors into `[n_seeds, n_batters]`, and runs the **pooled** bootstrap. Runs without
  `predictions_test.csv` (tested before this module existed) are left out of the bootstrap
  (`boot_seeds` counts the ones used); re-run `baseball-gnn test --run runs/<name>` to add them.
  Grouping is by config, so runs with the same settings but different names (e.g. `clip-l2h16-*`
  and `default-*`) share a group.
- `baseball-gnn pipeline --seeds 42 1 2 3 4 --name X` trains and tests `X-s42` … `X-s4`, then prints
  `compare` for them [09.2].

## 12.7 Reading the results

- **A model "beats" a reference only if the pooled CI upper bound is below 0** (`sig_beats_<ref>`).
  `beats_<ref>` (point estimate lower) and the per-seed count are shown, but they don't count as
  evidence on their own.
- (Old data) The test season had **84 batters**; with the current PA ≥ 50 pool it has 420 [10.8], so the 95% interval is about ±0.00012 wide. That is about 17% of
  the reference MSE (0.00068), so a model needs roughly 0.00056 to beat the references significantly.
  See [10.7].
- Ridge is the stronger reference on validation (0.00058 vs. 0.00074 for linear), though they tie on
  test (0.00068 each). Compare against both.

## 12.8 `ridge_node_base(refs, season, bmapping, features=None, path=GNN_DATA_DIR)` (residual models)

**Returns:** `Tensor[len(bmapping)]` with the ridge reference's prediction for every batter who has features in `season`
(index `bmapping[ID]`), 0 for absent batters. Unlike `reference_predictions` it doesn't need a next-season target.

With `model.residual_on = "ridge"`, `pipeline.load_graphs` [09.6] fits the references on `label_seasons(cfg)` (the same fit
`test` uses) and stores this tensor as `graph["batter"].base` on every train, val, and test graph. The model adds it to its
output [05.2]. On the training seasons the base is **in-sample** (ridge was fit on those rows), so the training residuals are
slightly smaller than on val/test. With ~2,800 labels and ~79 features the gap is small. At initialization the model's val and test
predictions equal ridge's to within 3e-8.

## 12.9 Rolling-origin evaluation (`pipeline.rolling`, `rolling_compare`)

One test season gives ~420 batters and wide intervals. `baseball-gnn rolling --name X --seeds ...` repeats the whole
train/validate/test cycle for several test seasons *T* (`rolling_folds`): **train on 2015..*T*−2, early-stop on *T*−1, test on *T***
(features *T*, targets *T*+1). Everything except the seasons comes from the config and flags. Hyperparameters were tuned on the
2022 validation season [10.9], so later folds are not perfectly clean of that choice. Runs are `runs/X-T<T>-s<seed>`
(`rolling_run_name`); finished ones are skipped, so an interrupted run resumes.

`rolling_compare(names)` returns three DataFrames:
- `per_fold`: per variant and season: n, model / linear / ridge / mean-baseline MSE, and diff vs ridge with a CI over that season.
- `pooled`: all seasons' test batter-seasons concatenated (seeds present in every fold only). Diff vs linear and ridge with
  the bootstrap **stratified by season** (`strata`), resampling seeds too.
- `pairwise`: `names[0]` vs each other name, same bootstrap, with the other variant's errors averaged over its seeds.

The references are refit per fold on that fold's training seasons. A batter appears once per test season, so the same player
can be in several folds; the bootstrap treats batter-seasons as independent.
