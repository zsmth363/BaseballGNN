# baseball-GNN

Graph neural networks over pitcher–batter matchups for predicting batter OBP.

## Setup

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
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
scripts/              entry points (fetch_data, preprocess, train_season_obp)
archive/              early prototypes, kept for reference
docs/                 project write-ups
```

## Usage

```
python scripts/fetch_data.py
python scripts/preprocess.py
python scripts/train_season_obp.py
```
