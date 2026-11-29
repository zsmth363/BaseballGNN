"""Project paths, resolved from this file so they don't depend on the working directory."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data"                   # raw season CSVs from pybaseball
GNN_DATA_DIR = DATA_DIR / "gnn_data_long"  # preprocessed node/edge CSVs
ID_MAP_DIR = ROOT / "id_maps"
LOG_DIR = ROOT / "logs"
FIGURES_DIR = ROOT / "figures"
