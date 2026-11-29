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
baseball-gnn fetch        pybaseball         -> data/{season}_{pitching,batting}_data.csv   [02]
(earlier, manual)         Statcast           -> data/{season}_pitch_data.csv                [02.4]
baseball-gnn preprocess   ID map + edges     -> data/gnn_data_long/*.csv (writes disabled)  [03.1]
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
| `fetch` | none | `data.fetch.main()` [02.2] |
| `preprocess` | none | `data.preprocessing.main()` [03.1] |
| `train` | config options (below) | `pipeline.train` [09.4] |
| `test` | `--run DIR` (default: latest run with a checkpoint), `--show` | `pipeline.test` [09.5] |
| `pipeline` | config options, `--with-data`, `--show` | optional fetch + preprocess, then train, then test on the new run |
| `compare` | `RUN...` (default: every tested run), `--out CSV` | `pipeline.compare` [09.8]: per-run and per-variant tables vs. the baseline |
| `feature-pca` | `--config`, `--seasons YEAR...`, `--top-n`, `--n-pcs`, `--out-dir` | `feature_analysis.analyze` [11.6]; seasons default to the config's train seasons |

**Config options** (on `train` and `pipeline`, added by `_add_config_args`):

| Flag | Overrides |
|---|---|
| `--config PATH` | TOML file to load (default `configs/default.toml`) |
| `--name NAME` | run directory name under `runs/` (default: timestamp `YYYYMMDD-HHMMSS`) |
| `--seed` | `seed` |
| `--epochs`, `--lr`, `--device {auto,cpu,cuda}` | `training.*` |
| `--hidden`, `--embed-dim` | `model.*` |
| `--train-seasons YEAR...`, `--val-season`, `--test-season` | `data.*` |
| `--current-obp` / `--no-current-obp` | `features.include_current_obp` |
| `--per-pa-rates` / `--no-per-pa-rates` | `features.per_pa_rates` |

`_build_config(args)` loads the TOML, then applies any flag that isn't `None`. `main(argv=None)`
catches `FileExistsError` (run name taken) and `FileNotFoundError` (no runs yet), prints
`error: ...`, and exits with status 1. Command handlers import their modules lazily, so `--help` is fast.

**To add a command:** write `cmd_<name>(args)`, register it in `build_parser()` with
`set_defaults(func=...)`, put the logic in package code (not in `cli.py`), and update this doc.

## 09.3 Run configuration

`configs/default.toml` is the default. Copy it to create experiment variants.

```toml
seed = 42
[data]        train_seasons = ["2015", ..., "2021"]   val_season = "2022"   test_season = "2023"
[features]    include_current_obp = true   per_pa_rates = true
[model]       embed_dim = 16   hidden = 64
[training]    epochs = 149   lr = 1e-4   device = "auto"
[evaluation]  top_n_features = 20
```

`run_config.py` mirrors this with dataclasses: `RunConfig(seed, data: DataConfig, features:
FeatureConfig, model: ModelConfig, training: TrainingConfig, evaluation: EvaluationConfig)`.
`FeatureConfig(include_current_obp=False, per_pa_rates=False)` is passed to graph building
[04.11].

**Dataclass defaults vs. `default.toml`:** dataclass defaults are the *legacy / option-off*
behavior, used when a key is missing (e.g. a checkpoint saved before an option existed loads as it
was trained). `default.toml` holds the *recommended* settings, which can differ: both feature
switches are on there but off in `FeatureConfig`. New options should follow this rule.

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
3. `load_graphs(cfg)` [09.6] builds and scales the graphs; prints the validation baseline MSE.
4. Builds `SeasonOBPModel` [05.2] from `cfg.model`, sized from the training graph's feature widths; `Adam(lr=cfg.training.lr)`.
5. Runs `cfg.training.epochs` epochs of `train_one_epoch` + `eval_epoch` [06.2–06.3], printing
   `Epoch NNN | Train x | Val y` each epoch.
6. Saves `checkpoint.pt`, `history.json`, and `figures/loss_curves.png` [08.2].

**Returns:** `Path` of the run directory.

**Checkpoint contents** (`torch.save` dict): `model_state`, `config` (dict), `pmapping` and
`bmapping` (`{int MLBAM ID: node index}`), `train_mean` (float, mean of masked train targets).
Load it with `torch.load(..., weights_only=False)`.

## 09.5 `pipeline.test(run_dir=None, show=False)`

1. Uses `run_dir`, or `latest_run_dir()` if none is given. Loads the checkpoint and rebuilds `RunConfig` from it.
2. `set_seed(cfg.seed)`; rebuilds graphs with `load_graphs(cfg)`. Scalers are refit on the same
   training data, which is deterministic. **Raises `RuntimeError`** if the rebuilt ID mappings
   differ from the checkpoint's, which means `data/gnn_data_long/` changed since training.
3. Loads the weights, evaluates the validation set, and predicts the test set [06.4].
4. Writes `metrics.json`: `test_season`, `target_season`, `n_test_batters`, `test_mse`, `test_mae`,
   `test_baseline_mse` (predict train mean), `beats_baseline`, `val_mse`, `val_baseline_mse`.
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
| `load_graphs(cfg)` | `(train_graph, val_graph, test_graph, pmapping, bmapping, train_mean)`, scaled [04.2, 04.8] |
| `build_model(cfg, graph, pmapping, bmapping)` | `SeasonOBPModel` sized from the mappings, `graph`'s pitcher/batter `x` widths, and `cfg.model` |
| `baseline_mse(graph, mean)` | MSE of predicting `mean` for the graph's masked batters |

## 09.7 Run directory layout (`runs/`, gitignored)

```
runs/<name>/
  config.toml          exact config used (reusable with --config)
  checkpoint.pt        weights + config + ID mappings + train mean
  history.json         train_loss[], val_loss[], val_baseline_mse
  metrics.json         written by test
  figures/
    loss_curves.png            (train)
    pred_vs_true_test.png      (test)
    pca_embeddings.png         (test)
    pca_raw_features.png       (test)
    feature_importance.png     (test)
```

Verified: `baseball-gnn train` with the default config reproduces the earlier seed-42 result
(final Val 0.0013), and `test` on that run reports `val_mse` 0.00126 and `test_mse` 0.00124 against
a test baseline of 0.00089.

## 09.8 `pipeline.compare(run_dirs=None)`

Reads `metrics.json` and the checkpoint config of each run (default: every run under `runs/` that
has a `metrics.json`). Raises `FileNotFoundError` if there are none.

**Returns:** `(per_run, by_variant)` DataFrames.
- `per_run`: `run`, `current_obp`, `per_pa_rates`, `seed`, `val_mse`, `val_baseline_mse`,
  `test_mse`, `test_baseline_mse`, `test_mae`, `beats_baseline`.
- `by_variant`: runs whose configs are identical except for `seed` are grouped. Columns:
  `current_obp`, `per_pa_rates`, `seeds`, the mean and std of `val_mse` and `test_mse`,
  `test_baseline_mse`, `beats_baseline` (number of seeds that beat it), and
  `test_mse_vs_baseline` (mean test MSE / baseline; below 1 is better than predicting the mean).

CLI: `baseball-gnn compare [RUN ...] [--out file.csv]` prints both tables and, with `--out`, also
writes `file.csv` and `file_by_variant.csv`.
