# BaseballGNN — project guide for Claude

Graph neural networks over MLB pitcher–batter matchups. The current goal is to predict each
batter's **next-season OBP** from this season's stats plus the graph of who faced whom.

- Remote: `git@github.com:zsmth363/BaseballGNN.git` (default branch `main`)
- Python 3.12, virtualenv at `.venv/`, package installed editable (`pip install -e .`)
- Core libraries: PyTorch, PyTorch Geometric (`HeteroData`, `HeteroConv`, `SAGEConv`), pandas,
  scikit-learn, matplotlib, pybaseball

## How to use these docs

Each section below summarizes one part of the code and points to a detailed doc in
`.claude/docs/`. Every detailed doc opens with a numbered **Index**, and its section headings carry
those numbers, so a reference like **[04.3]** means "`docs/04-hetero-dataset.md`, section 04.3".
Search a doc for its section number to jump straight there.

| Doc | Covers |
|---|---|
| [01-config-and-paths.md](docs/01-config-and-paths.md) | `paths.py`, `config.py`, `pyproject.toml`, `.gitignore` |
| [02-data-fetch.md](docs/02-data-fetch.md) | `data/fetch.py`, `data/sources.py` (Stats API, Savant, bWAR season tables; column sources) |
| [03-preprocessing.md](docs/03-preprocessing.md) | `data/preprocessing.py` (ID mapping, matchup OBP edges) |
| [04-hetero-dataset.md](docs/04-hetero-dataset.md) | `data/hetero_dataset.py` (graph construction), data file formats |
| [05-models.md](docs/05-models.md) | `models/` (three GNN classes) |
| [06-training.md](docs/06-training.md) | `training.py` (seed, train/eval loops) |
| [07-analysis.md](docs/07-analysis.md) | `analysis.py` (embeddings, PCA, permutation importance) |
| [08-visualization.md](docs/08-visualization.md) | `visualization.py` (figure functions, palette) |
| [09-cli-and-pipeline.md](docs/09-cli-and-pipeline.md) | `cli.py`, `run_config.py`, `pipeline.py`, `configs/`, run outputs |
| [10-archive-and-status.md](docs/10-archive-and-status.md) | `archive/`, known caveats, current results, open work |
| [11-feature-analysis.md](docs/11-feature-analysis.md) | `feature_analysis.py`: PCA of batter features vs next-season OBP, findings |
| [12-evaluation.md](docs/12-evaluation.md) | `evaluation.py`: linear and ridge reference models, paired bootstrap |
| [pybaseball/PYBASEBALL.md](pybaseball/PYBASEBALL.md) | the pybaseball library (data source): overview plus `pybaseball/docs/PB01–PB11`, cited as **[PBxx.y]** |

## Repository layout

```
src/baseball_gnn/
  paths.py            all filesystem paths, resolved from the package location
  config.py           feature field lists, feature dims, default season split
  data/
    fetch.py          season tables -> data/{season}_{pitching,batting}_data.csv
    sources.py        MLB Stats API + Baseball Savant + bWAR downloads and derived stats
    preprocessing.py  MLBAM ID mapping + pitcher-vs-batter OBP edge building
    hetero_dataset.py build PyG HeteroData train/val/test graphs from data/gnn_data_long/
  models/             OBPGraphModel, OBPGraphModelWithEmbeddings, SeasonOBPModel
  training.py         set_seed, train_one_epoch, eval_epoch, get_batter_predictions
  analysis.py         embedding PCA, permutation importance, feature names
  visualization.py    loss curves, pred-vs-true, PCA scatter, importance bars
  run_config.py       RunConfig dataclasses, TOML load/save
  pipeline.py         train / test steps used by the CLI
  feature_analysis.py PCA / correlation of batter features vs next-season OBP
  evaluation.py       reference models (linear, ridge) and paired bootstrap significance test
  cli.py, __main__.py `baseball-gnn` command (fetch, preprocess, train, test, pipeline, compare, rolling, rolling-compare, feature-pca)
configs/              run configuration TOML files (default.toml)
archive/              early prototypes, not imported by anything
docs/                 project write-up (milestone PDF)
data/, id_maps/       local data (gitignored, not in the repo)
runs/, analysis/, logs/  generated output (gitignored); figures/ is a leftover from the old script
```

## Section summaries

### Configuration and paths → [01]
`paths.py` defines `ROOT`, `DATA_DIR`, `GNN_DATA_DIR`, `ID_MAP_DIR`, `LOG_DIR`, `CONFIG_DIR`,
`RUNS_DIR`, `ANALYSIS_DIR`, all derived from `Path(__file__)`, so code works from any working directory **[01.1]**.
`config.py` holds `PITCHING_FIELDS` (98) and `BATTING_FIELDS` (80) as tuples (with `ID` first), the model input
sizes `PITCHING_DIM = 97` and `BATTING_DIM = 78` computed from them **[01.2]**. Never hardcode a path
or a feature size; import these. `MIN_PA` / `MIN_IP` (50) define the player pool **[03.7]**. Settings you might vary between experiments (seasons, epochs,
lr, model sizes, seed) live in the run config instead **[09.3]**.

### Data fetching → [02]
`data/fetch.py` (`baseball-gnn fetch`, about 25 s) builds season tables for 2015–2025 with `data/sources.py`. Sources: the **MLB Stats API**
(standard lines), **Baseball Savant** custom leaderboards (plate discipline, batted ball, expected stats, sprint speed,
pitch arsenal), and **Baseball-Reference bWAR** (via `pybaseball.bwar_bat/bwar_pitch`). All use MLBAM IDs, and none needs a key.
It writes only the pool (PA ≥ `MIN_PA`, IP ≥ `MIN_IP`), and only after every season downloads **[02.2, 02.6]**. The columns were checked
against the old FanGraphs data **[02.7]**. FanGraphs is no longer used: it blocks scripts (403 / CAPTCHA), and the old tables were qualified-only **[02.5]**. Pitch-level Statcast
download code exists but is commented out **[02.3]**.

### Preprocessing → [03]
`data/preprocessing.py` (`baseball-gnn preprocess`, about a minute) writes `data/gnn_data_long/` **[03.1]**. It filters each
season to the **player pool**: PA ≥ `MIN_PA` and IP ≥ `MIN_IP` (`config.py`, 50; `--min-pa`/`--min-ip`). It warns when the raw tables
are more restrictive than that, and records the pool in `pool.json` **[03.7]**. It keeps the MLBAM `ID` and drops players without one
(`GNN_data_preprocess`; legacy FanGraphs `IDfg` tables are mapped via `fetch_id_map`) **[03.2–03.3]**, and fills blank features (0 for pitch-usage shares, median otherwise) **[03.5]**.
It builds matchup edges `(pitcher, obp, batter)` from pitch-level data by computing each pair's OBP over
their plate appearances (`create_edge_tuples`, vectorized) **[03.4]**.

### Graph construction → [04]
`data/hetero_dataset.py` turns `data/gnn_data_long/` into PyG `HeteroData` graphs with node types
`pitcher` and `batter` and edge types `("pitcher","obp","batter")` plus the reverse
`("batter","rev_obp","pitcher")` **[04.1]**. `load_all_data` is the entry point **[04.2]**. A
season graph uses season *s* features and **season *s+1* OBP as the batter target** **[04.4–04.5]**. Its matchup edges
come from season *s* (`data.edge_season = "current"`, default config) or *s+1* (`"next"`, legacy, leaks the target season). With
`data.edge_weight = "pa"` (default) neighbors are averaged by plate appearances **[04.12]**. By default (`label_all_train_seasons`) there is one
labeled graph per training season. The legacy single training graph uses the last training season's features and
targets with edges from all training seasons **[04.3]**. `batter.mask` = 1 only for batters with
features in *s* and a target in *s+1*. `scale_graph_features` fits `StandardScaler`s on the train
graph only **[04.8]**. File formats are in **[04.9]**.

### Models → [05]
Three heterogeneous GraphSAGE models, all two `HeteroConv` layers over the obp/rev_obp edges:
- `SeasonOBPModel` — **the one in use**. Configurable number of conv layers (0 = plain MLP),
  width, dropout, and optional per-player embeddings. Predicts batter OBP per node via
  `predict_batter_OBP(x_dict)` **[05.2]**.
- `OBPGraphModel` — edge-level matchup OBP regression, lazy input sizes **[05.3]**.
- `OBPGraphModelWithEmbeddings` — edge-level with embeddings and global/pitcher/batter biases
  **[05.4]**.

The edge-level models expose `predict_obp(x_dict, data) -> (pred, src, dst)` and are **not**
compatible with the current training loop, which calls `predict_batter_OBP`.

### Training → [06]
`training.py`: `set_seed` (Python/NumPy/PyTorch) **[06.1]**, full-batch `train_one_epoch` with
masked MSE **[06.2]**, masked `eval_epoch` **[06.3]**, and `get_batter_predictions` returning masked
NumPy arrays **[06.4]**.

### Analysis → [07]
`analysis.py`: learned batter embeddings **[07.1]**, PCA of embeddings vs. raw features saved as
figures **[07.2]**, permutation importance over batter features **[07.3]**, and feature names in
column order **[07.4]**.

### Visualization → [08]
`visualization.py`: every function returns a matplotlib `Figure` and saves it when given `path`.
`plot_loss_curves`, `plot_pred_vs_true`, `plot_pca`, `plot_feature_importance` **[08.2–08.5]**,
plus `plot_explained_variance`, `plot_signed_bars`, `plot_pc_loadings` for the feature analysis **[08.6–08.8]**.
Shared light-mode palette and rc style **[08.1]**.

### CLI, run configuration, and pipeline → [09]
One command, `baseball-gnn` (or `python -m baseball_gnn`), with subcommands `fetch`, `preprocess`,
`train`, `test`, `pipeline`, `compare`, `rolling`, `rolling-compare`, `feature-pca` **[09.1–09.2]**. Settings come from `configs/default.toml`, and any
value can be overridden with a flag (`--epochs`, `--lr`, `--seed`, `--num-layers`, `--dropout`,
`--weight-decay`, `--patience`, `--all-seasons`, ...). Every hyperparameter is a config setting,
and the table of settings with their defaults is in **[09.3]**. `train` writes
a run to `runs/<name>/` (checkpoint, saved config, loss history and curve), with early stopping
that keeps the best validation weights **[09.4]**. `test` loads
a run (latest by default) and writes `metrics.json` (mean baseline plus linear and ridge references)
plus the evaluation figures **[09.5]**.
`--seeds 42 1 2 3 4` trains one run per seed. `test` also saves per-batter predictions
(`predictions_{val,test}.csv`) next to the reference models' predictions. `compare` tabulates runs
against the baseline and references, groups seeds of the same variant, and reports a pooled
bootstrap interval for the difference **[09.8]**.
Batter feature options (`[features]`: current-season OBP, per-PA rates; both on in
`default.toml`) are in **[04.11]**. Run
layout is in **[09.7]**.

### Feature analysis → [11]
`baseball-gnn feature-pca` pools batter-seasons, with features from season *s* and OBP from *s+1*.
It runs PCA on the standardized batter features, drops near-zero-variance components that come
from identities like H = 1B+2B+3B+HR **[11.3]**, correlates each PC with the target **[11.4]**,
and cross-checks with per-feature correlations **[11.5]**. It writes CSVs, a `summary.md`, and
five figures to `analysis/feature_pca/` **[11.7]**. Findings: plate discipline (PC3), playing
time (PC1), and power (PC2) track next-season OBP. Current-season OBP (r 0.51) beats every model
input. The 2020 short season distorts counting stats **[11.8]**. These findings are on the old FanGraphs features.

### Evaluation → [12]
`evaluation.py` fits two non-graph references on the same labeled training batter-seasons: `linear`
(current OBP only) and `ridge` (`RidgeCV` on all batter features) **[12.1–12.4]**. `paired_bootstrap`
resamples test batters (and seeds) to give a 95% CI for model MSE − reference MSE **[12.5]**. A model
counts as better only if the CI upper bound is below 0 **[12.7]**.

### Archive, caveats, status → [10]
`archive/` holds the first prototypes (homogeneous GAT hit predictor, etc.) **[10.1]**. Known
modeling caveats (target-season edges, now fixed by default) **[10.2]**. Current result: with the default setup (all-season
labels, small regularized GNN, early stopping) the model beats predicting the mean (test 0.69×)
but only ties a one-variable linear regression on current OBP **[10.6]**. Over 5 seeds with bootstrap
intervals it ties both linear and ridge; ridge is the stronger reference on validation, and 84 test
batters make intervals ≈ ±0.00012 **[10.7]**. Earlier setups and the
feature experiment are in **[10.3]**, **[10.5]**. **All of that is on the old qualified FanGraphs data.** On the current data
(MLB sources, PA/IP ≥ 50, 420 test batters) after re-tuning, the new default (1-layer GNN, lr 3e-2) and the MLP both **significantly
beat linear** over 5 seeds (test 0.00134 / 0.00130 vs 0.00149). Both **tie ridge** (0.00125), and the GNN ties the MLP, so the graph
has shown no value yet **[10.8, 10.9]**. Graphs now default to season-*s* matchup edges (no target-season leakage) with plate-appearance
edge weights; that changed nothing measurable (test 0.00131) **[04.12, 10.10]**. A residual model that learns a correction on top of
ridge (`model.residual_on = "ridge"`) ties ridge (0.00126 vs 0.00125); its correction is tiny and the graph version ties the MLP version **[10.11]**.
Rolling-origin evaluation over test seasons 2019–2024 (`baseball-gnn rolling`, 2,396 batter-seasons) confirms it with ~4× narrower intervals:
residual GNN, residual MLP, and plain MLP tie ridge; the plain GNN blows up on some seeds around the 2020 season and is significantly worse **[12.9, 10.12]**.

## Common commands

```
.venv\Scripts\activate
baseball-gnn pipeline                     # train + test with configs/default.toml
baseball-gnn train --name exp1 --epochs 300 --lr 5e-4
baseball-gnn test --run runs/exp1 --show  # omit --run to test the latest run
baseball-gnn train --config runs/exp1/config.toml --name exp1-repeat
baseball-gnn feature-pca                  # PCA of batter features vs target -> analysis/feature_pca/
baseball-gnn pipeline --current-obp --per-pa-rates --name both-s42   # feature options
baseball-gnn compare                      # all tested runs vs the baseline, grouped by variant
baseball-gnn pipeline --seeds 42 1 2 3 4 --name X   # one run per seed + pooled bootstrap vs references
baseball-gnn pipeline --num-layers 1 --hidden 32 --dropout 0.3 --name try1   # hyperparameters
baseball-gnn rolling --name R --seeds 42 1 2 3 4 [config flags]   # test seasons 2019-2024, one train/val/test per season
baseball-gnn rolling-compare R1 R2 ...    # pooled vs references, R1 vs each other
baseball-gnn fetch                        # re-download season stats (Stats API + Savant + bWAR), PA/IP >= 50
baseball-gnn preprocess --min-pa 100      # rebuild data/gnn_data_long/ for a player pool
```

There is no test suite. To check a change, run `baseball-gnn pipeline` and compare
`runs/<name>/metrics.json` against a previous run with the same config and seed.

## Conventions

- Import through the package (`from baseball_gnn.models import SeasonOBPModel`). `cli.py` only
  parses arguments; the logic lives in `pipeline.py` and the modules below it.
- Paths come from `baseball_gnn.paths`; feature fields and dims from `baseball_gnn.config`;
  experiment settings from the run config (`configs/*.toml` → `RunConfig`).
- Season identifiers are **strings** (`"2022"`); files are matched by substring on the filename.
- Pass `list(PITCHING_FIELDS)` / `list(BATTING_FIELDS)` copies; `GNN_data_preprocess` mutates its
  `fields` argument.
- Git workflow the user prefers: one branch per issue or feature, commit there, then merge into
  `main` with **`git merge --no-ff <branch>`** so each branch shows as its own loop in the history
  graph (never fast-forward). Ask before pushing.
- When the code changes, update the matching doc in `.claude/docs/` and this file.
