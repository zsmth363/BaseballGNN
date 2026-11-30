# 04 — Graph construction (`src/baseball_gnn/data/hetero_dataset.py`)

## Index
- 04.1 Graph schema
- 04.2 `load_all_data(path, train_seasons, val_season, test_season)`
- 04.3 `build_multi_season_graph(seasons, path, pmapping, bmapping)`
- 04.4 `build_season_graph(season, path, pmapping, bmapping)`
- 04.5 `load_batter_features(files, target_files, path, mapping, features=None)`
- 04.6 `load_pitcher_features(files, path, mapping, feature_dim)`
- 04.7 `load_edges(files, path, pmapping, bmapping)`, `build_global_mappings(all_files, path)`, `load_node_features_aligned(...)`
- 04.8 `scale_graphs(train_graphs, eval_graphs, clip_z=0.0)`
- 04.9 Input file formats (`data/gnn_data_long/`)
- 04.10 Sizes with the default split
- 04.11 Batter feature options: `batter_feature_frame`, `batter_feature_names`
- 04.12 Edge options: `edge_season`, `edge_weight` (`set_pa_edge_weights`)

---

## 04.1 Graph schema

Every graph is a `torch_geometric.data.HeteroData`:

| Key | Shape / dtype | Meaning |
|---|---|---|
| `["pitcher"].x` | `[num_pitchers, 97]` float32 | pitcher season stats; zero rows for pitchers absent that season |
| `["pitcher"].mask` | `[num_pitchers]` float32 0/1 | 1 if the pitcher has stats that season |
| `["batter"].x` | `[num_batters, 78 or 79]` float32 | batter season stats from `batter_feature_frame` [04.11]; default has no `ID`, no `OBP` |
| `["batter"].y` | `[num_batters]` float32 | **next-season OBP** (0 where unknown) |
| `["batter"].mask` | `[num_batters]` float32 0/1 | 1 if the batter has features this season **and** a target next season |
| `["pitcher","obp","batter"].edge_index` | `[2, E]` long | matchup edges (row 0 = pitcher index, row 1 = batter index) |
| `["pitcher","obp","batter"].y` | `[E]` float32 | matchup OBP; set on single-season graphs only, not the train graph. **Not used by `SeasonOBPModel`** |
| `["pitcher","obp","batter"].pa` | `[E]` float32 | plate appearances per pair (1 for files without a `pa` column); single-season graphs |
| `[...].edge_weight` (both edge types) | `[E]` float32 | only with `edge_weight="pa"`: PA normalized per destination node (sums to 1) [04.12] |
| `["batter","rev_obp","pitcher"].edge_index` | `[2, E]` long | the same edges reversed, so messages flow both ways |

Node count is **global** across all loaded seasons (see 04.7 mappings). Every graph has the same
node set and index, and players missing from a season are zero-filled and masked out.

## 04.2 `load_all_data(path, train_seasons, val_season, test_season, features=None, label_all_seasons=False)`

Main entry point.

| Arg | Type | Meaning |
|---|---|---|
| `path` | `str` or `Path` | directory of preprocessed CSVs, normally `GNN_DATA_DIR` |
| `train_seasons` | `list[str]` | e.g. `cfg.data.train_seasons` [09.3] |
| `val_season` | `str` | e.g. `"2022"` |
| `test_season` | `str` | e.g. `"2023"` |
| `features` | `FeatureConfig` or None | batter feature options [04.11]; passed down to every season graph |
| `label_all_seasons` | bool | True: one graph per training season via 04.4, so every season's batters are labeled. False (legacy): a single graph from 04.3 |

**Returns:** `(train_graphs, val_graph, test_graph, pmapping, bmapping)`
- `train_graphs`: `list[HeteroData]`, either one per training season (04.4) or a single 04.3 graph
- `val_graph`, `test_graph`: `HeteroData` from 04.4
- `pmapping` / `bmapping`: `dict[int MLBAM ID -> int node index]`

The seasons used for ID mappings include `test_season + 1`, so test-season targets can be found.
Files are selected by **substring match** of the season string in the filename.

## 04.3 `build_multi_season_graph(seasons, path, pmapping, bmapping, features=None)`

Builds the training graph.
- **Node features, targets, masks:** taken from the *last* season in `seasons` only (not
  averaged). With the default split that means 2021 features with 2022 OBP targets.
- **Edges:** concatenation of `build_season_graph(s)` edges for every `s` in `seasons`, i.e. the
  `{s+1}_pitcher_obp_batter.csv` files for 2016–2022. Duplicate pitcher–batter pairs across
  seasons stay as parallel edges.
- No edge `y` is stored.

**Returns:** `HeteroData`. This calls `build_season_graph` once more for the last season than
needed, so each training season's CSVs are read about twice.

## 04.4 `build_season_graph(season, path, pmapping, bmapping, features=None, edge_season="next", edge_weight="none")`

| Arg | Type | Meaning |
|---|---|---|
| `season` | `str` | season whose stats are the features |
| `path` | `str`/`Path` | `GNN_DATA_DIR` |
| `pmapping`, `bmapping` | `dict` | global ID→index maps |

Files used (by substring):
- features: `*{season}*pitching*`, `*{season}*batting*`
- batter targets: `*{season+1}*batting*` (its `OBP` column)
- edges: `*{season}*obp*` with `edge_season="current"` (default config), or `*{season+1}*obp*` with `"next"` (legacy, dataclass default) [04.12]

**Returns:** `(data, pmask, bmask)`: the `HeteroData` described in 04.1, plus the pitcher and
batter masks (same tensors as `data[...].mask`).

## 04.5 `load_batter_features(files, target_files, path, mapping, features=None)`

| Arg | Meaning |
|---|---|
| `files` | this season's batting CSV names |
| `target_files` | next season's batting CSV names |
| `path` | directory |
| `mapping` | `bmapping` |
| `features` | feature options [04.11]; the feature width is taken from the resulting table |

**Returns:** `(x, y, mask)`
- `x [N, F]`: each row is `batter_feature_frame(csv, features)` [04.11] (default F = 78: CSV row minus `ID` and `OBP`)
- `y [N]`: next-season `OBP` (0 if absent)
- `mask [N]`: `appeared_this_season * has_next_season_target`

Raises `KeyError` if a feature-file `ID` is not in `mapping`. Target-file IDs missing from the
mapping are skipped.

## 04.6 `load_pitcher_features(files, path, mapping, feature_dim)`

Same pattern for pitchers: **returns** `(x [N, 97], mask [N])`, where each row is the CSV row minus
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

## 04.8 `scale_graphs(train_graphs, eval_graphs, clip_z=0.0)`

Fits one `sklearn.preprocessing.StandardScaler` per node type on the rows of players **present**
that season (non-zero rows) across all `train_graphs`. It transforms every graph in both lists in
place. If `clip_z > 0`, scaled values are clipped to ±`clip_z` (config `data.clip_z`, 5 by default).
Absent players' rows are then set back to 0 (the training mean). Targets are not scaled.

Why clip: fit on present players from a single season, near-constant features blow up on other
seasons. `Rep/PA` reached |z| = 32 on 2022 when fit on 2021 alone [10.6].

**Returns:** `{"pitcher": StandardScaler, "batter": StandardScaler}`.

This replaced `scale_graph_features`, which fit on all rows including zero-filled absent players.
Because the model inputs changed, checkpoints from before the change are refused by `test` [09.5].

## 04.9 Input file formats (`data/gnn_data_long/`, 33 files for 2015–2025)

| File | Columns |
|---|---|
| `{season}_pitching_data.csv` | `ID` (MLBAM) + `PITCHING_FIELDS[1:]` (97 features) |
| `{season}_batting_data.csv` | `ID` + `BATTING_FIELDS[1:]` (79 columns: 78 features + `OBP`) |
| `{season}_pitcher_obp_batter.csv` | `pitcher` (MLBAM), `obp` (float, 0–1), `batter` (MLBAM) |

Produced by `preprocessing.py` [03.1] for the player pool (PA/IP ≥ `MIN_PA`/`MIN_IP` [03.7]); `pool.json` in the same folder records the minimums and counts. Column order must match `config` field order.

## 04.10 Sizes with the default split

1,081 pitchers and 1,448 batters in the global mapping. Edges with `edge_season="current"` (default): train 322,502 (7 season graphs) /
val 56,785 / test 65,522. With `"next"`: 329,647 / 65,522 / 64,327.
Labeled batters (`label_all_train_seasons`): train 2,800 / val 423 / test 420.
(Old qualified FanGraphs data: 236 pitchers, 438 batters, edges 25,519 / 3,941 / 4,831.)
Labeled batters (mask = 1): train 83 / val 86 / test 84.

## 04.11 Batter feature options

**`batter_feature_frame(df, features=None)`**: builds the batter feature table from one batting
CSV DataFrame. `features` is any object with bool attributes `include_current_obp` and
`per_pa_rates` (normally `run_config.FeatureConfig` [09.3]). `None` means both are False.

| Option | Effect |
|---|---|
| default | drop `ID` and `OBP`, giving 78 columns in CSV order (identical to the pre-option behavior) |
| `include_current_obp` | keep this season's `OBP` in its CSV position, giving 79 columns. Not leakage: the target is next season's OBP. |
| `per_pa_rates` | divide each `BATTING_COUNT_FIELDS` [01.2] column by `PA` and rename it `<stat>/PA`. PA and G stay raw, and rate and percentage stats are untouched. |

**Returns:** a float64 DataFrame without `ID`.

**`batter_feature_names(path, season, features=None)`**: the column names of that table for a
season's batting file, i.e. the `batter.x` column order. Used to label feature importance [07.4].

## 04.12 Edge options: `edge_season`, `edge_weight`

Both are `data.*` settings [09.3], passed by `load_all_data` to every graph builder. The dataclass defaults (`"next"`, `"none"`) keep
older checkpoints and configs reproducible. `configs/default.toml` uses `"current"` and `"pa"` [10.10].

- **`edge_season`**: which season's matchups connect the nodes of the graph for feature season *s*.
  - `"next"` (legacy): season *s+1*, the season being predicted. The graph then tells the model whom each batter will face in the
    target season, which you can't know when forecasting. Some edge pitchers have no season-*s* features (zero rows).
  - `"current"`: season *s*, the same season as the features, all known at prediction time. Every edge joins two players with features.
- **`edge_weight`**:
  - `"none"`: no edge weights. `SAGEConv` takes the plain mean of neighbor features, so a pitcher faced once counts as much as one faced 15 times.
  - `"pa"`: `set_pa_edge_weights(data, pa)` sets `edge_weight` = PA / (total PA into the destination node) on both edge types.
    Batters are normalized over the pitchers they faced, and pitchers over the batters they faced. The model then uses `GraphConv` with sum
    aggregation, which makes it a PA-weighted mean [05.2]. In the legacy multi-season graph, weights are normalized after concatenating seasons.
