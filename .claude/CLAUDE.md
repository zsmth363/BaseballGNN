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
| [02-data-fetch.md](docs/02-data-fetch.md) | `data/fetch.py` (downloading raw season stats) |
| [03-preprocessing.md](docs/03-preprocessing.md) | `data/preprocessing.py` (ID mapping, matchup OBP edges) |
| [04-hetero-dataset.md](docs/04-hetero-dataset.md) | `data/hetero_dataset.py` (graph construction), data file formats |
| [05-models.md](docs/05-models.md) | `models/` (three GNN classes) |
| [06-training.md](docs/06-training.md) | `training.py` (seed, train/eval loops) |
| [07-analysis.md](docs/07-analysis.md) | `analysis.py` (embeddings, PCA, permutation importance) |
| [08-visualization.md](docs/08-visualization.md) | `visualization.py` (figure functions, palette) |
| [09-scripts.md](docs/09-scripts.md) | `scripts/` entry points and the end-to-end pipeline |
| [10-archive-and-status.md](docs/10-archive-and-status.md) | `archive/`, known caveats, current results, open work |

## Repository layout

```
src/baseball_gnn/
  paths.py            all filesystem paths, resolved from the package location
  config.py           feature field lists, feature dims, default season split
  data/
    fetch.py          pybaseball -> data/{season}_{pitching,batting}_data.csv
    preprocessing.py  MLBAM ID mapping + pitcher-vs-batter OBP edge building
    hetero_dataset.py build PyG HeteroData train/val/test graphs from data/gnn_data_long/
  models/             OBPGraphModel, OBPGraphModelWithEmbeddings, SeasonOBPModel
  training.py         set_seed, train_one_epoch, eval_epoch, get_batter_predictions
  analysis.py         embedding PCA, permutation importance, feature names
  visualization.py    loss curves, pred-vs-true, PCA scatter, importance bars
scripts/              thin entry points: fetch_data.py, preprocess.py, train_season_obp.py
archive/              early prototypes, not imported by anything
docs/                 project write-up (milestone PDF)
data/, id_maps/       local data (gitignored, not in the repo)
figures/, logs/       generated output (gitignored)
```

## Section summaries

### Configuration and paths → [01]
`paths.py` defines `ROOT`, `DATA_DIR`, `GNN_DATA_DIR`, `ID_MAP_DIR`, `LOG_DIR`, `FIGURES_DIR`,
all derived from `Path(__file__)`, so scripts work from any working directory **[01.1]**.
`config.py` holds `PITCHING_FIELDS` (77) and `BATTING_FIELDS` (91) as tuples, the model input
sizes `PITCHING_DIM = 76` and `BATTING_DIM = 89` computed from them, and the default split
`TRAIN_SEASONS` 2015–2021 / `VAL_SEASON` 2022 / `TEST_SEASON` 2023 **[01.2]**. Never hardcode a path
or a feature size; import these.

### Data fetching → [02]
`data/fetch.py` downloads FanGraphs season stats via `pybaseball.pitching_stats` /
`batting_stats` (min 50 PA/IP) for 2015–2025 into `data/` **[02.2]**. Pitch-level Statcast
download code exists but is commented out **[02.3]**.

### Preprocessing → [03]
`data/preprocessing.py` maps FanGraphs IDs to MLBAM IDs (`GNN_data_preprocess`, `fetch_id_map`)
**[03.2–03.3]** and builds matchup edges `(pitcher, obp, batter)` from pitch-level data by
computing each pair's OBP over their plate appearances (`create_edge_tuples`) **[03.4]**.
Note: `main()` currently has its `to_csv` writes commented out, so it produces no files; the
contents of `data/gnn_data_long/` came from an earlier run **[03.1]**.

### Graph construction → [04]
`data/hetero_dataset.py` turns `data/gnn_data_long/` into PyG `HeteroData` graphs with node types
`pitcher` and `batter` and edge types `("pitcher","obp","batter")` plus the reverse
`("batter","rev_obp","pitcher")` **[04.1]**. `load_all_data` is the entry point **[04.2]**. A
season graph uses season *s* features, **season *s+1* OBP as the batter target**, and season *s+1*
matchup edges **[04.4–04.5]**. The training graph uses the last training season's features and
targets with edges from all training seasons **[04.3]**. `batter.mask` = 1 only for batters with
features in *s* and a target in *s+1*. `scale_graph_features` fits `StandardScaler`s on the train
graph only **[04.8]**. File formats are in **[04.9]**.

### Models → [05]
Three heterogeneous GraphSAGE models, all two `HeteroConv` layers over the obp/rev_obp edges:
- `SeasonOBPModel` — **the one in use**. Concatenates learned per-player embeddings to stats and
  predicts batter OBP per node via `predict_batter_OBP(x_dict)` **[05.2]**.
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
`plot_loss_curves`, `plot_pred_vs_true`, `plot_pca`, `plot_feature_importance` **[08.2–08.5]**.
Shared light-mode palette and rc style **[08.1]**.

### Scripts and pipeline → [09]
Pipeline: `scripts/fetch_data.py` → `scripts/preprocess.py` → `scripts/train_season_obp.py`
**[09.1]**. The training script takes `--seed` (default 42), `--out-dir` (default `figures/`), and
`--show`; it trains for 149 epochs with Adam (lr 1e-4) and writes five PNGs **[09.4]**.

### Archive, caveats, status → [10]
`archive/` holds the first prototypes (homogeneous GAT hit predictor, etc.) **[10.1]**. Known
modeling caveats such as target-season edges in the graph **[10.2]**. Current result: the model
does not yet beat the predict-the-mean baseline **[10.3]**.

## Common commands

```
.venv\Scripts\activate
python scripts/train_season_obp.py                 # train + save figures to figures/
python scripts/train_season_obp.py --seed 7 --show
python scripts/fetch_data.py                       # re-download season stats (slow)
```

There is no test suite. To check a change, run the training script and compare its final
`Train` / `Val` losses and figures against a previous run with the same seed.

## Conventions

- Import through the package (`from baseball_gnn.models import SeasonOBPModel`); scripts in
  `scripts/` should only parse arguments and call package code.
- Paths come from `baseball_gnn.paths`; feature fields, dims, and seasons from `baseball_gnn.config`.
- Season identifiers are **strings** (`"2022"`); files are matched by substring on the filename.
- Pass `list(PITCHING_FIELDS)` / `list(BATTING_FIELDS)` copies; `GNN_data_preprocess` mutates its
  `fields` argument.
- Git workflow the user prefers: one branch per issue or feature, commit there, then merge into
  `main` with **`git merge --no-ff <branch>`** so each branch shows as its own loop in the history
  graph (never fast-forward). Ask before pushing.
- When the code changes, update the matching doc in `.claude/docs/` and this file.
