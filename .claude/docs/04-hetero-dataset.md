# 04 — Graph construction (`src/baseball_gnn/data/hetero_dataset.py`)

## Index
- 04.1 Graph schema
- 04.2 `load_all_data(path, train_seasons, val_season, test_season)`
- 04.3 `build_multi_season_graph(seasons, path, pmapping, bmapping)`
- 04.4 `build_season_graph(season, path, pmapping, bmapping)`
- 04.5 `load_batter_features(files, target_files, path, mapping, feature_dim)`
- 04.6 `load_pitcher_features(files, path, mapping, feature_dim)`
- 04.7 `load_edges(files, path, pmapping, bmapping)`, `build_global_mappings(all_files, path)`, `load_node_features_aligned(...)`
- 04.8 `scale_graph_features(train_graph, val_graph, test_graph)`
- 04.9 Input file formats (`data/gnn_data_long/`)
- 04.10 Sizes with the default split

---

## 04.1 Graph schema

Every graph is a `torch_geometric.data.HeteroData`:

| Key | Shape / dtype | Meaning |
|---|---|---|
| `["pitcher"].x` | `[num_pitchers, 76]` float32 | pitcher season stats; zero rows for pitchers absent that season |
| `["pitcher"].mask` | `[num_pitchers]` float32 0/1 | 1 if the pitcher has stats that season |
| `["batter"].x` | `[num_batters, 89]` float32 | batter season stats (no `ID`, no `OBP`) |
| `["batter"].y` | `[num_batters]` float32 | **next-season OBP** (0 where unknown) |
| `["batter"].mask` | `[num_batters]` float32 0/1 | 1 if the batter has features this season **and** a target next season |
| `["pitcher","obp","batter"].edge_index` | `[2, E]` long | matchup edges (row 0 = pitcher index, row 1 = batter index) |
| `["pitcher","obp","batter"].y` | `[E]` float32 | matchup OBP; set on single-season graphs only, not the train graph |
| `["batter","rev_obp","pitcher"].edge_index` | `[2, E]` long | the same edges reversed, so messages flow both ways |

Node count is **global** across all loaded seasons (see 04.7 mappings). Every graph has the same
node set and index, and players missing from a season are zero-filled and masked out.

## 04.2 `load_all_data(path, train_seasons, val_season, test_season)`

Main entry point.

| Arg | Type | Meaning |
|---|---|---|
| `path` | `str` or `Path` | directory of preprocessed CSVs, normally `GNN_DATA_DIR` |
| `train_seasons` | `list[str]` | e.g. `cfg.data.train_seasons` [09.3] |
| `val_season` | `str` | e.g. `"2022"` |
| `test_season` | `str` | e.g. `"2023"` |

**Returns:** `(train_graph, val_graph, test_graph, pmapping, bmapping)`
- graphs: `HeteroData` (train from 04.3, val/test from 04.4)
- `pmapping` / `bmapping`: `dict[int MLBAM ID -> int node index]`

The seasons used for ID mappings include `test_season + 1`, so test-season targets can be found.
Files are selected by **substring match** of the season string in the filename.

## 04.3 `build_multi_season_graph(seasons, path, pmapping, bmapping)`

Builds the training graph.
- **Node features, targets, masks:** taken from the *last* season in `seasons` only (not
  averaged). With the default split that means 2021 features with 2022 OBP targets.
- **Edges:** concatenation of `build_season_graph(s)` edges for every `s` in `seasons`, i.e. the
  `{s+1}_pitcher_obp_batter.csv` files for 2016–2022. Duplicate pitcher–batter pairs across
  seasons stay as parallel edges.
- No edge `y` is stored.

**Returns:** `HeteroData`. This calls `build_season_graph` once more for the last season than
needed, so each training season's CSVs are read about twice.

## 04.4 `build_season_graph(season, path, pmapping, bmapping)`

| Arg | Type | Meaning |
|---|---|---|
| `season` | `str` | season whose stats are the features |
| `path` | `str`/`Path` | `GNN_DATA_DIR` |
| `pmapping`, `bmapping` | `dict` | global ID→index maps |

Files used (by substring):
- features: `*{season}*pitching*`, `*{season}*batting*`
- batter targets: `*{season+1}*batting*` (its `OBP` column)
- edges: `*{season+1}*obp*` (next season's matchups)

**Returns:** `(data, pmask, bmask)`: the `HeteroData` described in 04.1, plus the pitcher and
batter masks (same tensors as `data[...].mask`).

## 04.5 `load_batter_features(files, target_files, path, mapping, feature_dim)`

| Arg | Meaning |
|---|---|
| `files` | this season's batting CSV names |
| `target_files` | next season's batting CSV names |
| `path` | directory |
| `mapping` | `bmapping` |
| `feature_dim` | `BATTING_DIM` (89) |

**Returns:** `(x, y, mask)`
- `x [N, 89]`: each row is the CSV row minus `ID` and `OBP`, in CSV column order
- `y [N]`: next-season `OBP` (0 if absent)
- `mask [N]`: `appeared_this_season * has_next_season_target`

Raises `KeyError` if a feature-file `ID` is not in `mapping`. Target-file IDs missing from the
mapping are skipped.

## 04.6 `load_pitcher_features(files, path, mapping, feature_dim)`

Same pattern for pitchers: **returns** `(x [N, 76], mask [N])`, where each row is the CSV row minus
`ID`. No target.

## 04.7 Helpers

**`load_edges(files, path, pmapping, bmapping)`**: reads `pitcher,obp,batter` CSVs and maps IDs
to indices. **Returns** `(edge_index [2, E] long, edge_attr [E] float32 OBP)`. If there are no files
it returns empty tensors. An ID missing from the mappings would become NaN and corrupt the long
cast. That can't happen with current data, because edges only contain players from the node files.

**`build_global_mappings(all_files, path)`**: collects `ID`s from every `*pitching*` and
`*batting*` file in `all_files`. **Returns** `(pmapping, bmapping)`, with IDs sorted ascending and
indexed from 0.

**`load_node_features_aligned(files, path, mapping, feature_dim)`**: generic version of 04.6 that
prints a warning if a CSV has NaNs. **Unused.**

## 04.8 `scale_graph_features(train_graph, val_graph, test_graph)`

Fits one `sklearn.preprocessing.StandardScaler` per node type on **all rows** of the train graph's
`x`, zero-filled absent players included. It transforms all three graphs in place (assigning new
tensors).

**Returns:** `(train_graph, val_graph, test_graph, p_scaler, b_scaler)`. Targets are not scaled.

## 04.9 Input file formats (`data/gnn_data_long/`, 33 files for 2015–2025)

| File | Columns |
|---|---|
| `{season}_pitching_data.csv` | `ID` (MLBAM) + `PITCHING_FIELDS[1:]` (76 features) |
| `{season}_batting_data.csv` | `ID` + `BATTING_FIELDS[1:]` (90 columns: 89 features + `OBP`) |
| `{season}_pitcher_obp_batter.csv` | `pitcher` (MLBAM), `obp` (float, 0–1), `batter` (MLBAM) |

Produced by `preprocessing.py` [03.1]. Column order must match `config` field order.

## 04.10 Sizes with the default split

236 pitchers and 438 batters in the global mapping. Edges: train 25,519 / val 3,941 / test 4,831.
Labeled batters (mask = 1): train 83 / val 86 / test 84.
