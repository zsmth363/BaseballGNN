# 09 — CLI, run configuration, and pipeline

## Index
- 09.1 End-to-end flow
- 09.2 CLI commands (`src/baseball_gnn/cli.py`)
- 09.3 Run configuration (`configs/*.toml`, `src/baseball_gnn/run_config.py`)
- 09.4 `pipeline.train(cfg, run_name=None)`
- 09.5 `pipeline.test(run_dir=None, show=False)`
- 09.6 Pipeline helpers
- 09.7 Run directory layout
- 09.8 `pipeline.compare(run_dirs=None)`

---

## 09.1 End-to-end flow

```
baseball-gnn fetch        Stats API+Savant+bWAR -> data/{season}_{pitching,batting}_data.csv [02]
(earlier, manual)         Statcast           -> data/{season}_pitch_data.csv                [02.4]
baseball-gnn preprocess   pool + IDs + edges -> data/gnn_data_long/*.csv, pool.json        [03.1]
baseball-gnn train        graphs + training  -> runs/<name>/checkpoint.pt, history, loss curve
baseball-gnn test         evaluate test set  -> runs/<name>/metrics.json + figures
baseball-gnn pipeline     train then test (add --with-data to fetch + preprocess first)
```

`data/gnn_data_long/` already exists, so day to day only `train` / `test` / `pipeline` are needed.
`python -m baseball_gnn <command>` is equivalent to `baseball-gnn <command>`. The `baseball-gnn`
executable is installed into `.venv/Scripts/` by `pip install -e .` from `[project.scripts]` in
`pyproject.toml` [01.3].

## 09.2 CLI commands (`src/baseball_gnn/cli.py`)

| Command | Arguments | Does |
|---|---|---|
| `fetch` | `--min-pa`, `--min-ip` | `data.fetch.main(...)` [02.2]: MLB Stats API, Baseball Savant, and bWAR tables for PA/IP ≥ pool minimums (default `config.MIN_PA/MIN_IP` = 50), about 25 s |
| `preprocess` | `--min-pa`, `--min-ip` | `data.preprocessing.main(...)` [03.1]: filters to the pool [03.7], writes node/edge files |
| `train` | config options (below) | `pipeline.train` [09.4] |
| `test` | `--run DIR` (default: latest run with a checkpoint), `--show` | `pipeline.test` [09.5] |
| `pipeline` | config options, `--with-data` (+ `--min-pa`, `--min-ip`), `--show` | optional fetch + preprocess, then train, then test on the new run; with `--seeds`, one run per seed followed by `compare` on them |
| `compare` | `RUN...` (default: every tested run), `--out CSV` | `pipeline.compare` [09.8]: per-run and per-variant tables vs. the baseline and references, plus the pooled bootstrap [12.5] |
| `rolling` | config options, `--name` (required), `--seeds`, `--test-seasons YEAR...` (default 2019–2024), `--first-season` (2015) | `pipeline.rolling` [12.9]: per test season *T*, train on first..*T*−2, validate on *T*−1, test on *T*; runs `<name>-T<T>-s<seed>`; resumes (skips runs with `metrics.json`); then `rolling-compare` on it |
| `rolling-compare` | `NAME...`, `--out PATH` | `pipeline.rolling_compare` [12.9]: per-season and pooled MSE vs references (season-stratified bootstrap), and the first name vs each other |
| `feature-pca` | `--config`, `--seasons YEAR...`, `--top-n`, `--n-pcs`, `--out-dir` | `feature_analysis.analyze` [11.6]; seasons default to the config's train seasons |

**Config options** (on `train` and `pipeline`, added by `_add_config_args`):

| Flag | Overrides |
|---|---|
| `--config PATH` | TOML file to load (default `configs/default.toml`) |
| `--name NAME` | run directory name under `runs/` (default: timestamp `YYYYMMDD-HHMMSS`) |
| `--seed` | `seed` |
| `--seeds SEED...` | one run per seed, named `<name>-s<seed>` (name defaults to a timestamp); overrides `--seed` |
| `--epochs` (max), `--lr`, `--weight-decay`, `--patience`, `--device {auto,cpu,cuda}` | `training.*` |
| `--num-layers`, `--hidden`, `--embed-dim`, `--dropout`, `--residual-on {none,ridge}` | `model.*` |
| `--train-seasons YEAR...`, `--val-season`, `--test-season`, `--clip-z`, `--edge-season {next,current}`, `--edge-weight {none,pa}` | `data.*` |
| `--all-seasons` / `--no-all-seasons` | `data.label_all_train_seasons` |
| `--current-obp` / `--no-current-obp` | `features.include_current_obp` |
| `--per-pa-rates` / `--no-per-pa-rates` | `features.per_pa_rates` |

`_build_config(args)` loads the TOML, then applies any flag that isn't `None`. `main(argv=None)`
catches `FileExistsError` (run name taken), `FileNotFoundError` (no runs yet), and `RuntimeError`
(e.g. an old-format checkpoint or changed data), prints
`error: ...`, and exits with status 1. Command handlers import their modules lazily, so `--help` is fast.

**To add a command:** write `cmd_<name>(args)`, register it in `build_parser()` with
`set_defaults(func=...)`, put the logic in package code (not in `cli.py`), and update this doc.

## 09.3 Run configuration

`configs/default.toml` is the default. Copy it to create experiment variants.

| Key | `default.toml` | Dataclass default (legacy) | Meaning |
|---|---|---|---|
| `seed` | 42 | 42 | [06.1] |
| `data.train_seasons` / `val_season` / `test_season` | 2015–2021 / 2022 / 2023 | same | feature seasons; targets are the next season |
| `data.label_all_train_seasons` | **true** | false | one labeled graph per training season (2,800 labels; 585 on the old data) vs. only the last season's [04.2] |
| `data.clip_z` | **5.0** | 0.0 | clip standardized features to ±this; 0 = off [04.8] |
| `data.edge_season` | **"current"** | "next" | season-*s* matchups (no target-season information) vs. season *s+1* [04.12] |
| `data.edge_weight` | **"pa"** | "none" | plate-appearance-weighted vs. plain mean over neighbors [04.12] |
| `features.include_current_obp` | **true** | false | [04.11] |
| `features.per_pa_rates` | **true** | false | [04.11] |
| `model.num_layers` | **1** | 2 | conv layers; 0 = MLP on batter features [05.2]. 0 and 1 tie on the current data [10.9] |
| `model.hidden` | **16** | 64 | conv/MLP width |
| `model.embed_dim` | **0** | 16 | per-player embedding; 0 = none |
| `model.dropout` | **0.2** | 0.0 | |
| `model.residual_on` | "none" | "none" | "ridge": learn a correction to the ridge reference's prediction [05.2, 12.8, 10.11] |
| `training.epochs` | **1000** | 149 | maximum epochs |
| `training.lr` | **3e-2** | 1e-4 | AdamW learning rate (1e-3 until 2026-11-29; underfits on the PA ≥ 50 data [10.9]) |
| `training.weight_decay` | **1e-2** | 0.0 | AdamW decoupled weight decay |
| `training.patience` | **100** | 0 | early stopping; 0 = off [09.4] |
| `training.device` | auto | auto | `auto`, `cpu`, `cuda` |
| `evaluation.top_n_features` | 20 | 20 | bars in the importance chart |

The `default.toml` values were chosen by mean validation MSE over 3 seeds [10.6].

`run_config.py` mirrors this with dataclasses: `RunConfig(seed, data: DataConfig, features:
FeatureConfig, model: ModelConfig, training: TrainingConfig, evaluation: EvaluationConfig)`.
`cfg.features` is passed to graph building [04.11].

**Dataclass defaults vs. `default.toml`:** dataclass defaults are the *legacy / option-off*
behavior, used when a key is missing (e.g. a checkpoint saved before an option existed loads as it
was trained). `default.toml` holds the *recommended* settings, which can differ (bold in the
table above). New options should follow this rule.

| Function | Args | Returns |
|---|---|---|
| `load_config(path=None)` | TOML path, default `CONFIG_DIR/default.toml` | `RunConfig`; seasons coerced to `str` |
| `RunConfig.from_dict(d)` | nested dict (TOML or checkpoint) | `RunConfig`; unknown keys raise `TypeError` |
| `RunConfig.to_dict()` | | nested dict (`dataclasses.asdict`) |
| `to_toml(cfg)` | `RunConfig` | TOML text (written as `runs/<name>/config.toml`) |

A run's saved `config.toml` can be passed back with `--config` to repeat that run exactly.
**To add a setting:** add a field to the right dataclass, put it in `default.toml`, use it in
`pipeline.py`, and add a CLI override in `_add_config_args` / `_build_config` if it's useful.

Fixed constants (feature fields and dims) stay in `config.py` [01.2]. Anything you might vary
between experiments belongs in the run config.

## 09.4 `pipeline.train(cfg, run_name=None)`

1. `new_run_dir(run_name)` creates `runs/<name>/figures/` and writes `config.toml`.
2. `set_seed(cfg.seed)` [06.1]; resolves the device.
3. `load_graphs(cfg)` [09.6] builds and scales the graphs, then prints the number of training
   labels and the validation baseline MSE.
4. Builds `SeasonOBPModel` [05.2] from `cfg.model`, sized from the training graph's feature widths,
   with `AdamW(lr, weight_decay)`.
5. Runs up to `cfg.training.epochs` epochs of `train_one_epoch` (on all training graphs) and
   `eval_epoch` [06.2–06.3], printing `Epoch NNN | Train x | Val y`. It tracks the best validation
   MSE. If `patience > 0`, it stops after `patience` epochs without improvement and **restores the
   best epoch's weights**. With `patience = 0` it keeps the final weights (legacy). Training loss
   includes dropout, so it can sit above validation loss.
6. Saves `checkpoint.pt`, `history.json` (losses, `best_epoch`, `best_val_loss`, `epochs_run`,
   `n_train_labels`), and `figures/loss_curves.png` with the best epoch marked [08.2].

**Returns:** `Path` of the run directory.

**Checkpoint contents** (`torch.save` dict): `format` (`CHECKPOINT_FORMAT`, currently 2), `model_state`, `config` (dict), `pmapping` and
`bmapping` (`{int MLBAM ID: node index}`), `train_mean` (float, mean of masked train targets).
Load it with `torch.load(..., weights_only=False)`.

## 09.5 `pipeline.test(run_dir=None, show=False)`

`test` rebuilds graphs from the **current** `data/gnn_data_long/`. Runs trained before 2026-11-29 (old FanGraphs
features: 76 pitcher / 89 batter columns) can't be re-tested on the current data because the feature widths differ.
Their `metrics.json` files are still valid, and `compare` still reads them.

1. Uses `run_dir`, or `latest_run_dir()` if none is given. Loads the checkpoint and rebuilds `RunConfig` from it.
   **Raises `RuntimeError`** if the checkpoint `format` isn't `CHECKPOINT_FORMAT`. Format 1 (no
   key) predates the scaling change [04.8]. Its inputs can't be rebuilt, so retrain from its `config.toml`.
2. `set_seed(cfg.seed)`; rebuilds graphs with `load_graphs(cfg)`. Scalers are refit on the same
   training data, which is deterministic. **Raises `RuntimeError`** if the rebuilt ID mappings
   differ from the checkpoint's, which means `data/gnn_data_long/` changed since training.
3. Loads the weights and fits the reference models (`linear`, `ridge`) on the labeled training
   seasons [12.3]. For val and test it builds a per-batter table with `prediction_table` [09.6] and
   saves it as `predictions_val.csv` / `predictions_test.csv` (`ID`, `target`, `gnn`, `linear`, `ridge`).
4. Writes `metrics.json`: `test_season`, `target_season`, `n_test_batters`, `test_mse`, `test_mae`,
   `test_baseline_mse` (predict train mean), `beats_baseline`; for each reference `<ref>` in
   (`linear`, `ridge`): `test_<ref>_mse`, `beats_<ref>` (point estimate), `diff_vs_<ref>` (GNN MSE
   minus reference MSE), `diff_vs_<ref>_ci` (`[low, high]`, 95% paired bootstrap over test batters
   [12.5]), `sig_beats_<ref>` (CI upper bound below 0); then `val_mse`, `val_baseline_mse`,
   `val_linear_mse`, `val_ridge_mse`, and `ridge_alpha`.
5. Figures: `pred_vs_true_test.png` [08.3], two PCA plots [07.2], and `feature_importance.png`
   [07.3, 08.5].
6. `plt.show()` if `show`, then closes all figures.

**Returns:** the metrics `dict`.

## 09.6 Pipeline helpers

| Function | Returns |
|---|---|
| `resolve_device(name)` | `torch.device`; `"auto"` → CUDA if available, else CPU |
| `new_run_dir(name=None)` | new `Path` under `RUNS_DIR`; raises `FileExistsError` if it exists |
| `latest_run_dir()` | run with the newest `checkpoint.pt`; raises `FileNotFoundError` if none |
| `load_graphs(cfg)` | `(train_graphs: list, val_graph, test_graph, pmapping, bmapping, train_mean)`, scaled with `cfg.data.clip_z` [04.2, 04.8]. With `model.residual_on = "ridge"` it also fits the references and sets `batter.base` on every graph [12.8] |
| `label_seasons(cfg)` | feature seasons whose batters are labeled in training (all train seasons, or just the last) |
| `prediction_table(model, graph, bmapping, refs, cfg, season, device)` | DataFrame `ID`, `target`, `gnn`, `linear`, `ridge` for the graph's labeled batters; joins GNN predictions (node index → ID via `bmapping`) to `evaluation.reference_predictions` [12.4]. Raises `RuntimeError` if the two batter sets or targets differ. |
| `build_model(cfg, graph, pmapping, bmapping)` | `SeasonOBPModel` sized from the mappings, `graph`'s pitcher/batter `x` widths, and `cfg.model` |
| `baseline_mse(graph, mean)` | MSE of predicting `mean` for the graph's masked batters |

## 09.7 Run directory layout (`runs/`, gitignored)

```
runs/<name>/
  config.toml          exact config used (reusable with --config)
  checkpoint.pt        format + weights (best epoch with early stopping) + config + ID mappings + train mean
  history.json         train_loss[], val_loss[], val_baseline_mse, best_epoch, best_val_loss, epochs_run, n_train_labels
  metrics.json         written by test
  predictions_val.csv  per-batter target + GNN / linear / ridge predictions (test)
  predictions_test.csv same for the test season; compare uses it for the pooled bootstrap
  figures/
    loss_curves.png            (train)
    pred_vs_true_test.png      (test)
    pca_embeddings.png         (test)
    pca_raw_features.png       (test)
    feature_importance.png     (test)
```

Verified: `baseball-gnn pipeline` with the current `default.toml` (seed 42) stops early at epoch
260, keeps epoch 210, and reports `val_mse` 0.00075 and `test_mse` 0.00074, against a mean baseline
of 0.00102 and a linear reference of 0.00068. These numbers are identical to tuning run
`clip-l2h16-s42` [10.6], and to `default-s42` from the 5-seed run in [10.7].

## 09.8 `pipeline.compare(run_dirs=None)`

Reads `metrics.json` and the checkpoint config of each run (default: every run under `runs/` that
has a `metrics.json`). Raises `FileNotFoundError` if there are none.

**Returns:** `(per_run, by_variant)` DataFrames.
- `per_run`: `run`, `current_obp`, `per_pa_rates`, `seed`, `val_mse`, `val_baseline_mse`,
  `test_mse`, `test_baseline_mse`, `test_mae`, `beats_baseline`, `test_linear_mse`, `beats_linear`,
  `test_ridge_mse`, `beats_ridge` (blank for runs tested before those references existed).
- `by_variant`: runs whose configs are identical except for `seed` are grouped. Columns: `name`
  (run name minus a trailing `-s<seed>`), `current_obp`, `per_pa_rates`, `seeds`, the mean and std of `val_mse` and `test_mse`,
  `test_baseline_mse`, `beats_baseline` (number of seeds that beat it), `test_linear_mse`,
  `beats_linear`, `test_ridge_mse`, `beats_ridge` (seed counts),
  `test_mse_vs_baseline` (mean test MSE / baseline; below 1 is better than predicting the mean),
  and, from the pooled bootstrap over batters and seeds [12.5], `diff_vs_<ref>`, `<ref>_ci_low`,
  `<ref>_ci_high`, `sig_beats_<ref>` for each reference, plus `boot_seeds` (how many of the group's
  runs have a `predictions_test.csv` and were used; runs tested before it existed are skipped, and
  all columns are NaN if none have it). Raises `RuntimeError` if the used runs were tested on different batters.

CLI: `baseball-gnn compare [RUN ...] [--out file.csv]` prints both tables (the variant table
without the bootstrap columns), then one bootstrap line per variant:
`name (K of N seeds)  linear: diff [low, high]  ridge: diff [low, high]`, marked `significant` when the
upper bound is below 0. With `--out` it also writes `file.csv` and `file_by_variant.csv` (all columns).
