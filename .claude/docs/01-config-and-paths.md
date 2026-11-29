# 01 — Configuration and paths

## Index
- 01.1 `paths.py` — filesystem locations
- 01.2 `config.py` — feature fields and dimensions
- 01.3 `pyproject.toml` — packaging
- 01.4 `.gitignore` — what is not tracked

---

## 01.1 `src/baseball_gnn/paths.py`

Module-level `pathlib.Path` constants. All derive from the package's own location, so they are
correct regardless of the current working directory.

| Constant | Value | Contents |
|---|---|---|
| `ROOT` | `Path(__file__).resolve().parents[2]` | repository root |
| `DATA_DIR` | `ROOT / "data"` | raw season CSVs from pybaseball |
| `GNN_DATA_DIR` | `DATA_DIR / "gnn_data_long"` | preprocessed node and edge CSVs (model input) |
| `ID_MAP_DIR` | `ROOT / "id_maps"` | per-season FanGraphs↔MLBAM ID maps (legacy, no longer written) |
| `LOG_DIR` | `ROOT / "logs"` | `preprocessing.log` |
| `CONFIG_DIR` | `ROOT / "configs"` | run configuration TOML files [09.3] |
| `RUNS_DIR` | `ROOT / "runs"` | one subdirectory per training run [09.7] |
| `ANALYSIS_DIR` | `ROOT / "analysis"` | outputs of analysis commands, e.g. `feature-pca` [11.7] |

`ROOT` relies on the `src/baseball_gnn/paths.py` depth. If the file moves, fix `parents[2]`.

## 01.2 `src/baseball_gnn/config.py`

| Name | Type | Value / meaning |
|---|---|---|
| `MIN_PA` | `int` = **50** | player pool: a batter-season is a node only with PA ≥ this. Used by `fetch` (`qual=`) and enforced by `preprocess` [02.2, 03.7]; `--min-pa` overrides |
| `MIN_IP` | `int` = **50** | player pool: minimum pitcher IP; `--min-ip` overrides |
| `PITCHING_FIELDS` | `tuple[str]`, 98 items | pitcher node feature columns built by `data/sources.py` (Stats API + Savant + bWAR, sources in [02.6]). Index 0 is `"ID"` (MLBAM). |
| `BATTING_FIELDS` | `tuple[str]`, 80 items | batter node feature columns, index 0 `"ID"`. Includes `"OBP"` (computed exactly from counts). |
| `PITCH_USAGE_FIELDS` | `tuple[str]` | `FF% SI% FC% SL% CU% CH% FS%`: pitch-usage shares, filled with 0 when missing [03.5] |
| `BATTING_COUNT_FIELDS` | `tuple[str]`, 33 items | batter stats that grow with playing time (AB, H, HR, BB, SO, Pitches, GB/FB/LD/PU counts, WAR and bWAR run components, ...). With `features.per_pa_rates` they are divided by PA and renamed `<stat>/PA` [04.11]. PA and G stay raw. |
| `PITCHING_DIM` | `int` = `len(PITCHING_FIELDS) - 1` = **97** | pitcher feature size (drops `ID`) |
| `BATTING_DIM` | `int` = `len(BATTING_FIELDS) - 2` = **78** | **default** batter feature size (drops `ID` and `OBP`); 79 with `features.include_current_obp`. Code that builds models reads the width from the graph instead [09.6]. |

Fields are tuples so they can't be mutated by accident. Callers that need a list must pass a
copy (`list(PITCHING_FIELDS)`), because `GNN_data_preprocess` [03.3] can overwrite `fields[0]` (legacy `IDfg` input).

The season split and other experiment settings are not here; they are in the run config [09.3].

The CSVs in `data/gnn_data_long/` must have exactly these columns (with `ID` first) for the dims to
hold. Batter column order in the CSV defines feature order; see `get_batter_feature_names` [07.4].

## 01.3 `pyproject.toml`

Minimal setuptools config: project `baseball-gnn` 0.1.0, `requires-python >= 3.11` (for `tomllib`),
packages found under `src/`. `[project.scripts]` installs the `baseball-gnn` command [09.2]. Dependencies are **not** declared here; they live in `requirements.txt`. Install with:

```
pip install -r requirements.txt
pip install -e .
```

The editable install makes `baseball_gnn` importable from any directory and puts `baseball-gnn` on
the venv's PATH. Re-run it after changing `[project.scripts]`.

## 01.4 `.gitignore`

Ignores `/data`, `/id_maps`, `/runs/`, `/analysis/`, `/figures/` (old script output), `logs/`, `*.log`, `__pycache__/`, `*.egg-info/`, `.venv/`.
`/data` and `/id_maps` are anchored to the root on purpose; an unanchored `data` pattern once
hid `src/baseball_gnn/data/` from git.
