# baseball-GNN

Graph neural networks over pitcher–batter matchups for predicting batter OBP.

## Setup

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .          # installs the baseball-gnn command
```

## Layout

```
src/baseball_gnn/
  paths.py            project paths (data/, id_maps/, logs/)
  config.py           feature fields, feature dims, default season splits
  data/
    fetch.py          download season stats via pybaseball -> data/
    preprocessing.py  build node/edge CSVs -> data/gnn_data_long/
    hetero_dataset.py build HeteroData graphs from data/gnn_data_long/
  models/             OBPGraphModel, OBPGraphModelWithEmbeddings, SeasonOBPModel
  training.py         train/eval loops
  analysis.py         embedding PCA, permutation importance
  run_config.py       run settings loaded from configs/*.toml
  pipeline.py         train / test steps
  evaluation.py       reference models (linear, ridge) and bootstrap significance test
  feature_analysis.py PCA / correlation of features vs target
  cli.py              the baseball-gnn command
configs/              run configuration files (default.toml)
runs/                 one folder per training run (checkpoint, metrics, figures)
analysis/             outputs of analysis commands (feature-pca)
archive/              early prototypes, kept for reference
docs/                 project write-ups
```

## Usage

```
baseball-gnn pipeline                        # train + test with configs/default.toml
baseball-gnn train --name exp1 --epochs 300  # train only; any config value can be overridden
baseball-gnn test --run runs/exp1            # evaluate a run (default: latest)
baseball-gnn pipeline --current-obp --per-pa-rates   # batter feature options
baseball-gnn compare                         # compare tested runs against the baseline
baseball-gnn pipeline --seeds 42 1 2 3 4 --name exp   # 5 seeds + bootstrap vs linear/ridge references
baseball-gnn pipeline --hidden 32 --dropout 0.3 --patience 100   # any hyperparameter (see configs/default.toml)
baseball-gnn feature-pca                     # PCA of batter features vs next-season OBP
baseball-gnn fetch                           # re-download raw season stats
baseball-gnn preprocess                      # rebuild model input CSVs
baseball-gnn <command> --help                # all options
```
