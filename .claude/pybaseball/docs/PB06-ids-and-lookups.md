# PB06 — Player and team IDs (`playerid_lookup.py`, `teamid_lookup.py`)

## Index
- PB06.1 `chadwick_register(save=False)`
- PB06.2 `playerid_lookup(last, first=None, fuzzy=False, ignore_accents=False)`, `player_search_list`
- PB06.3 `playerid_reverse_lookup(player_ids, key_type='mlbam')`
- PB06.4 Team IDs: `team_ids`, `fangraphs_teams`, `mlb_team_id`, `_generate_teams`
- PB06.5 Which ID each data source uses

---

## PB06.1 `chadwick_register(save=False)`

- If `<cache_dir>/chadwick-register.csv` exists, it reads that file and makes no download.
- Otherwise it downloads `github.com/chadwickbureau/register/archive/refs/heads/master.zip`, concatenates every
  `people*.csv`, and keeps `name_last, name_first, key_mlbam, key_retro, key_bbref, key_fangraphs, mlb_played_first, mlb_played_last`.
- Drops rows where all of the MLB-only columns are NaN, so the result is **major leaguers only**.
- `key_mlbam` and `key_fangraphs` are filled with **-1** where missing and cast to int.
- `save=True` writes the CSV to the cache dir. The function is also wrapped in `df_cache` [PB08].
- The download is the whole register repository as a zip, so the first call is slow. Pass `save=True` once to keep a local CSV.

## PB06.2 `playerid_lookup(last, first=None, fuzzy=False, ignore_accents=False)`

- Uses a module-level `_PlayerSearchClient`, created lazily on the first call (it loads the register once per process).
- Names are lowercased on both sides. With `first=None` it matches on last name only.
- `fuzzy=True`: if nothing matches exactly, it returns the 5 nearest `"first last"` names by `difflib.get_close_matches`.
- `ignore_accents=True` (clone only): strips accents from the query **and permanently rewrites the
  cached table's name columns** for the rest of the process.
- `player_search_list([(last, first), ...])` calls `search` for each pair, but uses `DataFrame.append`,
  which was **removed in pandas 2.0**, so it raises `AttributeError` there [PB11.1]. Loop over `playerid_lookup` instead.

## PB06.3 `playerid_reverse_lookup(player_ids, key_type='mlbam')`

- `key_type` ∈ `'mlbam', 'retro', 'bbref', 'fangraphs'`. Anything else raises `ValueError`.
- Returns `table[table[f"key_{key_type}"].isin(player_ids)]`, with all ID columns, the name, and first/last MLB season.
- IDs must match the column dtype: ints for `mlbam`/`fangraphs`, strings for `retro`/`bbref`.
- Missing IDs just drop out, so **the result can have fewer rows than the input**. A FanGraphs ID can map
  to `key_mlbam == -1` when Chadwick has no MLBAM ID [PB11.3].
- BaseballGNN's `fetch_id_map` (in `data/preprocessing.py`) calls this with `key_type="fangraphs"` on the `IDfg` column and maps the result to `key_mlbam` [03.3].

## PB06.4 Team IDs

- `team_ids(season=None, league='ALL')` (alias `fangraphs_teams`) reads the bundled `data/fangraphs_teams.csv`
  with columns `yearID, lgID, teamID, franchID, teamIDfg, teamIDBR, teamIDretro` (Lahman to FanGraphs to bref to Retrosheet).
  If the file is missing, it regenerates it.
- `_generate_teams()` (`make generate-team-ids`) joins Lahman `teams_core()` to FanGraphs team batting
  (1876 to now) on manual matches, then on `teamID`, `franchID`, `teamIDBR`, initials, and city prefix, then fuzzy-matches the rest
  with `_front_loaded_ratio`. It raises if anything stays unmatched.
- `teamid_lookup.mlb_team_id(team_name)` (not exported) maps a team name with spaces and dashes removed and lowercased
  (e.g. `"redsox"`) to the MLB.com numeric team ID, using `data/mlb_url_team_ID.csv`. Used by `top_prospects`.

## PB06.5 Which ID each data source uses

| Source | Player ID column | Register key |
|---|---|---|
| FanGraphs leaderboards [PB02] | `IDfg` | `key_fangraphs` |
| Statcast / Savant [PB03, PB04] | `batter`, `pitcher`, `player_id` | `key_mlbam` |
| bref range stats [PB05.2] | `mlbID` | `key_mlbam` |
| bref splits, bWAR [PB05] | `player_ID` / `playerid` | `key_bbref` (bWAR also has `mlb_ID`) |
| Lahman [PB07.1] | `playerID` | Lahman's own ID (`people()` has `bbrefID`, `retroID`) |
| Retrosheet [PB07.2] | 8-character IDs | `key_retro` |
