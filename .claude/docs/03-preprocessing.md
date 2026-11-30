# 03 — Preprocessing (`src/baseball_gnn/data/preprocessing.py`)

## Index
- 03.1 `main(min_pa=MIN_PA, min_ip=MIN_IP)`
- 03.2 `fetch_id_map(df, id_col, id_type)`
- 03.3 `GNN_data_preprocess(data, fields)`
- 03.4 `create_edge_tuples(pitching_df, batting_df, seq_df)`
- 03.5 `fill_missing_features(df)`
- 03.6 Logging
- 03.7 `filter_pool(df, col, minimum, season)` and `pool.json`

---

## 03.1 `main(min_pa=MIN_PA, min_ip=MIN_IP)`

**Returns:** `None`. Entry point: `baseball-gnn preprocess [--min-pa N] [--min-ip N]` [09.2]. Takes about a minute for 2015–2025.

1. Configures logging to `logs/preprocessing.log` [03.6] and creates `GNN_DATA_DIR`.
2. Finds the seasons from `data/{season}_pitch_data.csv` filenames and opens that season's
   `_pitching_data.csv` and `_batting_data.csv` by name.
3. For each season:
   - pitchers: `filter_pool(..., "IP", min_ip)` [03.7] → `GNN_data_preprocess(..., list(PITCHING_FIELDS))` → `gnn_data_long/{season}_pitching_data.csv`
   - batters: `filter_pool(..., "PA", min_pa)` → `GNN_data_preprocess(..., list(BATTING_FIELDS))` → `gnn_data_long/{season}_batting_data.csv`
   - edges: reads only the 6 needed Statcast columns → `create_edge_tuples` [03.4] → `gnn_data_long/{season}_pitcher_obp_batter.csv`
4. Writes `gnn_data_long/pool.json` with the minimums and per-season node and edge counts [03.7].

Current output (MLB-sources data, PA/IP ≥ 50): 414–567 batters, 81–357 pitchers, and 6k–66k edges per season (`pool.json`); takes about 45 s.
Checked on 2026-11-29: run on the old qualified-only FanGraphs raw tables, it reproduces the previous `gnn_data_long/`
files for 2015–2024 exactly (edge OBPs to within float roundoff). Retraining `runs/default-s42/config.toml`
gives identical metrics. 2025 changed: 12 batters (and 3 pitchers) that had no MLBAM ID in the older file now map, so it has 4,787 edges instead of 4,153.
The default split doesn't use 2025.

## 03.2 `fetch_id_map(df, id_col, id_type)`

Looks up player IDs in other systems through `pybaseball.playerid_reverse_lookup` (network call the first time, [PB06.3]).

| Arg | Type | Meaning |
|---|---|---|
| `df` | `DataFrame` | must contain `id_col` |
| `id_col` | `str` | column holding IDs to look up (e.g. `"IDfg"`) |
| `id_type` | `str` | key type: `'mlbam'`, `'retro'`, `'bbref'`, or `'fangraphs'` |

**Returns:** `DataFrame` from pybaseball with columns including `key_fangraphs`, `key_mlbam`,
`key_bbref`, `key_retro`, and names.

## 03.3 `GNN_data_preprocess(data, fields)`

Selects feature columns with the MLBAM `ID` first (the ID Statcast uses). Current raw tables already have `ID` [02.2]. Legacy FanGraphs tables have `IDfg`, which is mapped through the Chadwick register.

| Arg | Type | Meaning |
|---|---|---|
| `data` | `DataFrame` | one season of pitching or batting stats (already pool-filtered) |
| `fields` | `list[str]` | columns to keep; `fields[0]` is `"ID"` (current data, no lookup) or `"IDfg"` (legacy FanGraphs, mapped via 03.2) |

**Returns:** `DataFrame` with columns `["ID", *fields[1:]]`, where `ID` is the int MLBAM ID, and a fresh index.
- `IDfg` path only: duplicate `key_fangraphs` rows in the lookup are removed before mapping.
- Players with no MLBAM match (NaN or `-1`) are **dropped** and logged. They can't join to edges or targets.
- Missing feature values are filled by `fill_missing_features` [03.5].

**Side effect (`IDfg` path):** sets `fields[0] = "ID"` in place, so always pass a fresh copy.

## 03.4 `create_edge_tuples(pitching_df, batting_df, seq_df)`

Builds matchup edges: the OBP each batter had against each pitcher in one season.

| Arg | Type | Meaning |
|---|---|---|
| `pitching_df` | `DataFrame` | output of 03.3 for pitchers (uses `ID`) |
| `batting_df` | `DataFrame` | output of 03.3 for batters (uses `ID`) |
| `seq_df` | `DataFrame` | Statcast pitch-level rows for the season |

**Returns:** `DataFrame` with columns `["pitcher", "obp", "batter", "pa"]`, one row per pool pitcher–batter pair
that met at least once and had a countable plate appearance. Rows are ordered by `pitching_df` order, then `batting_df` order.

**Method (vectorized):** keep rows where both players are in the pool. A plate appearance is a
`(pitcher, batter, game_pk, at_bat_number)` group, and its outcome is `events` on the row with the highest `pitch_number`.
Then sum per pair:
- Numerator (on base): `single`, `double`, `triple`, `home_run`, `walk`, `intent_walk`, `hit_by_pitch`
- Denominator: an at-bat event list (strikeout, outs, hits, errors, fielder's choice, double/triple
  plays, and `ejection`), plus walks, HBP, `sac_fly`, and `sac_fly_double_play`
- A pair with denominator 0 is logged and skipped.
- `pa` = the pair's denominator (plate appearances counted toward OBP), the edge weight for `data.edge_weight = "pa"` [04.12].
  2023: median 2 PA per pair, 36% of pairs have 1 PA, 87% have ≤ 3, 0.3% have ≥ 10; 63% of edge OBPs are exactly 0 or 1.

This gives the same output as the old per-pair loop (checked on 2016 and 2023), but takes about 0.1 s per season instead of 13–24 s,
and its cost doesn't grow with pitchers × batters. All game types in the pitch file count (spring training and
postseason included) [PB03.1].

## 03.5 `fill_missing_features(df)`

Some cells are blank: velocity and usage for pitch types a pitcher doesn't throw, `GB/FB`/`HR/FB` with no fly balls, and missing `SprintSpeed` [02.6].
- Pitch-usage shares `config.PITCH_USAGE_FIELDS` (`FF% SI% FC% SL% CU% CH% FS%`): filled with **0** (the pitcher doesn't throw it).
- Every other feature: filled with the **season median** of that column, or 0 if the whole column is missing.
- Counts per column are logged. For example, 2015 pitchers: 301 of 329 missing `FS%`/`FSv`, and 203 missing `FC%`/`FCv`.

## 03.6 Logging

`logger = logging.getLogger(__name__)` at module level. `logging.basicConfig(...)` runs inside
`main()` only, writing to `LOG_DIR / "preprocessing.log"` in overwrite mode, so importing the module
never touches the log. The log records pool sizes, dropped IDs, filled values, and pairs with no OBP plate appearances.

## 03.7 `filter_pool(df, col, minimum, season)` and `pool.json`

The **player pool**: batter-seasons with `PA >= MIN_PA` and pitcher-seasons with `IP >= MIN_IP`
(`config.py`, both 50 [01.2]). `filter_pool` keeps `df[col] >= minimum` and logs kept/total counts.
If the raw table's smallest value is more than 2× the minimum, it prints a **WARNING**: the download was
more restrictive than the pool (e.g. qualified-only), so players are missing and `fetch` should be re-run [02.5].
`IP` is true innings (outs / 3) in the current data. Legacy FanGraphs tables used thirds notation (`50.1` = 50⅓), which also compares correctly to the minimum.

`gnn_data_long/pool.json`: `{"min_pa", "min_ip", "seasons": {season: {"batters", "pitchers", "edges"}}}`.
It records which pool the graph files were built from.
