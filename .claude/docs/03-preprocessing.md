# 03 — Preprocessing (`src/baseball_gnn/data/preprocessing.py`)

## Index
- 03.1 `main()` and its current state
- 03.2 `fetch_id_map(df, id_col, id_type)`
- 03.3 `GNN_data_preprocess(data, fields)`
- 03.4 `create_edge_tuples(pitching_df, batting_df, seq_df)`
- 03.5 `pb_OBP(df_groups)` (stub)
- 03.6 Logging

---

## 03.1 `main()` and its current state

**Arguments:** none. **Returns:** `None`. Entry point: `baseball-gnn preprocess` [09.2].

1. Configures logging to `logs/preprocessing.log` [03.6] and creates `GNN_DATA_DIR`.
2. Lists `DATA_DIR` files containing `"pitching"`, `"batting"`, and `"pitch_"`, then `zip`s the
   three lists together. This assumes `os.listdir` returns them in matching season order
   (it does on Windows/NTFS, which sorts alphabetically). Season is parsed from the pitch file name.
3. For each season: runs `GNN_data_preprocess` on pitching (with `list(PITCHING_FIELDS)`) and on
   batting (with `list(BATTING_FIELDS)`), then reads the pitch-level file.

**Current state:** the `to_csv` writes for node files and the `create_edge_tuples` call are
**commented out**, so `main()` only prints each pitch file's column count and writes nothing. The
files in `data/gnn_data_long/` came from an earlier run with those lines enabled. To regenerate
them, uncomment:
- `pitching_df.to_csv(GNN_DATA_DIR/pfile)`
- `batting_df.to_csv(GNN_DATA_DIR/bfile)`
- `edge_df = create_edge_tuples(...)` and its `to_csv(f"{season}_pitcher_obp_batter.csv")`

## 03.2 `fetch_id_map(df, id_col, id_type)`

Looks up player IDs in other systems through `pybaseball.playerid_reverse_lookup` (network call).

| Arg | Type | Meaning |
|---|---|---|
| `df` | `DataFrame` | must contain `id_col` |
| `id_col` | `str` | column holding IDs to look up (e.g. `"IDfg"`) |
| `id_type` | `str` | key type: `'mlbam'`, `'retro'`, `'bbref'`, or `'fangraphs'` |

**Returns:** `DataFrame` from pybaseball with columns including `key_fangraphs`, `key_mlbam`,
`key_bbref`, `key_retro`, and names.

## 03.3 `GNN_data_preprocess(data, fields)`

Selects feature columns and swaps FanGraphs IDs for MLBAM IDs (which is what Statcast uses).

| Arg | Type | Meaning |
|---|---|---|
| `data` | `DataFrame` | one season of FanGraphs pitching or batting stats |
| `fields` | `list[str]` | columns to keep; **`fields[0]` must be `"IDfg"`** |

**Returns:** `DataFrame` with columns `["ID", *fields[1:]]`, where `ID` is the MLBAM ID. Players
whose FanGraphs ID has no MLBAM match get `ID = NaN`.

**Side effect:** sets `fields[0] = "ID"` in place, so always pass a fresh copy.

## 03.4 `create_edge_tuples(pitching_df, batting_df, seq_df)`

Builds matchup edges: the OBP each batter had against each pitcher in one season.

| Arg | Type | Meaning |
|---|---|---|
| `pitching_df` | `DataFrame` | output of 03.3 for pitchers (uses `ID`) |
| `batting_df` | `DataFrame` | output of 03.3 for batters (uses `ID`) |
| `seq_df` | `DataFrame` | Statcast pitch-level rows for the season |

**Returns:** `DataFrame` with columns `["pitcher", "obp", "batter"]`, one row per pitcher–batter pair
that met at least once and had a countable plate appearance.

**Method:** for every (pitcher, batter) pair (an O(P×B) filter loop, slow, with a tqdm bar), groups
rows by `(game_pk, at_bat_number)`. Each plate appearance's outcome is `events` on the row with the
highest `pitch_number`.
- Numerator (on base): `single`, `double`, `triple`, `home_run`, `walk`, `intent_walk`, `hit_by_pitch`
- Denominator: an at-bat event list (strikeout, outs, hits, errors, fielder's choice, double/triple
  plays, and `ejection`), plus walks, HBP, `sac_fly`, and `sac_fly_double_play`
- A pair with denominator 0 is logged and skipped.

Only qualified players (those in the node files) can appear in edges.

## 03.5 `pb_OBP(df_groups)`

Empty stub (`pass`). Intended to compute OBP from a groupby of a pair's plate appearances.

## 03.6 Logging

`logger = logging.getLogger(__name__)` at module level. `logging.basicConfig(...)` runs inside
`main()` only, writing to `LOG_DIR / "preprocessing.log"` in overwrite mode, so importing the module
never touches the log.
