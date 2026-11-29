# PB11 — Caveats and how BaseballGNN uses pybaseball

## Index
- PB11.1 Bugs and gotchas found in the code
- PB11.2 Every pybaseball call in BaseballGNN
- PB11.3 Data-quality notes for the OBP model
- PB11.4 Functions worth considering for future features

---

## PB11.1 Bugs and gotchas found in the code (local clone, HEAD `e588989`)

| # | Where | Problem | Workaround |
|---|---|---|---|
| 1 | `statcast_batter_run_value`, `statcast_pitcher_run_value` | `try: ... return data` followed by `finally: raise KeyError(...)`. A `raise` in `finally` overrides the `return`, so **these always raise** | fetch the Savant `swing-take` CSV URL directly |
| 2 | `player_search_list` | uses `DataFrame.append`, removed in pandas 2.0, so it raises `AttributeError` | loop over `playerid_lookup` and `pd.concat` |
| 3 | `statcast_pitcher` | throws away `sanitize_input`'s result and then `assert start_dt and end_dt` | always pass both dates (`statcast_batter` does not have this problem) |
| 4 | `BRefSession.get` (clone) | returns `-1` on any request error, so callers then fail with `AttributeError: 'int' object has no attribute 'content'` | read the printed `Error:` line above the traceback; usually a 429 or a block [PB05.1] |
| 5 | `playerid_lookup(..., ignore_accents=True)` | rewrites the shared lookup table's name columns for the rest of the process | none needed; later searches also match accent-free names |
| 6 | `utils.split_request` | comment says 60-day chunks, code uses 2190 days | none needed |
| 7 | `fetch` docstring | says `split_seasons` defaults to False; it is **True** | none needed |
| 8 | `statcast_catcher_framing` | `print(data)` left in | ignore |
| 9 | `STATCAST_VALID_DATES` | stops at 2020; later years use Mar 15 – Nov 15, which includes spring training | filter `game_type == "R"` [PB03.1] |
| 10 | `statcast_single_game` | returns `None` (not an empty frame) when there is no data | check for None |
| 11 | `autoload_cache` | reads the config from the default dir even when `PYBASEBALL_CACHE` points elsewhere | ignore |
| 12 | FanGraphs scraping | parses `leaders-legacy.aspx` HTML, so a site redesign or anti-bot 403 breaks `batting_stats` / `pitching_stats` everywhere | If it breaks, check the upstream issue tracker. The FanGraphs JSON API (`/api/leaders/major-league/data`) is the usual replacement |
| 13 | Cache keys | depend on how the call is written (positional vs. keyword, defaults left out) [PB08.3] | call the same way every time |

## PB11.2 Every pybaseball call in BaseballGNN

| BaseballGNN location | Call | Notes |
|---|---|---|
| `data/fetch.py` (module import) | `pb.cache.enable()` | turns caching on persistently for the machine [PB08.1] |
| `data/fetch.py: main()` | `pb.pitching_stats(season, qual=min_ip)` for 2015–2025 → `data/{season}_pitching_data.csv` | `qual` = **min IP** (`config.MIN_IP` = 50) [PB02.2] |
| `data/fetch.py: main()` | `pb.batting_stats(season, qual=min_pa)` → `data/{season}_batting_data.csv` | `qual` = **min PA** (`config.MIN_PA` = 50). Writes only after every season downloads [02.2] |
| `data/fetch.py` (commented out) | `pb.statcast(f"{season}-01-01", f"{season}-12-31")` | would pull every pitch, including spring training and postseason [PB03.1] |
| `data/preprocessing.py: fetch_id_map` | `pb.playerid_reverse_lookup(fg_ids, key_type="fangraphs")` | `IDfg` → `key_mlbam` [PB06.3] |

Installed version: PyPI 2.2.7 in `.venv`, which differs from the clone [PB01.4]. The FanGraphs and
reverse-lookup code paths used here are the same in both.

## PB11.3 Data-quality notes for the OBP model

1. **The CSVs in `data/` are qualified-only, not PA/IP ≥ 50.** Row counts per season are 93–146 batters
   with min PA ≈ 502 (186 in 2020), and 39–78 pitchers with min IP ≈ 162 (60 in 2020). The cache records in
   `~/.pybaseball/cache` show these files were fetched as `batting_stats(season)` / `pitching_stats(season)`
   **without** `qual`, so `qual=None` gave FanGraphs' qualified default [PB02.2]. Only one cached call
   (pitching 2015) used `qual=50`. `fetch.py` as it is now would produce tables several times larger. The
   qualified-only data likely contributes to the small labeled set ("84 test batters" [10.7]).
   Re-running `baseball-gnn fetch` re-downloads, because the cache entries expired on 2025-12-09 [PB08.7].
   **Status (2026-11-29):** `preprocess` now enforces PA/IP ≥ 50 itself and warns about qualified-only input [03.7].
   But the re-fetch fails: FanGraphs returns **HTTP 403** to the PyPI 2.2.7 scraper (#12 in PB11.1), so the raw tables are still qualified-only [02.5].
2. **Players traded mid-season** appear once in FanGraphs with `Team = "- - -"` (combined line). That is what
   you want for season features. Lahman and bref range stats split them by stint instead.
3. **ID mapping gaps**: `playerid_reverse_lookup` silently drops FanGraphs IDs not in the Chadwick register,
   and can return `key_mlbam = -1`. `GNN_data_preprocess` now drops and logs those players [03.3].
4. **Percentages are fractions** (`BB% = 0.109`), so they are already on a similar scale to OBP. That doesn't matter much
   because `scale_graph_features` standardizes everything anyway [04.8].
5. **`FB%` vs `FB% (Pitch)`**: the first is the batter's fly-ball rate, and the second is the share of fastballs the batter saw [PB09.9].
6. **2020** is a 60-game season, so the qualified thresholds drop (186 PA / 60 IP) and counting stats shrink [11.8].
7. **Statcast edges**: `batter` and `pitcher` are MLBAM IDs, which matches the mapped `ID`. Compute matchup OBP only on
   rows with non-null `events` (one per PA), and keep only `game_type == "R"` [PB03.6].

## PB11.4 Functions worth considering for future features

| Idea | Function | Doc |
|---|---|---|
| Marcel projected OBP as a stronger non-graph reference | `MarcelProjectionsBatting` (Lahman-based) | PB10.1 |
| Batter quality-of-contact / expected stats | `statcast_batter_expected_stats`, `statcast_batter_exitvelo_barrels`, `statcast_batter_percentile_ranks` | PB04.1 |
| Pitcher arsenal as pitcher-node features | `statcast_pitcher_arsenal_stats`, `statcast_pitcher_pitch_arsenal` | PB04.2 |
| Handedness on edges | Statcast `stand`, `p_throws`, or `get_splits` platoon splits | PB03.6, PB05.6 |
| Speed (affects BABIP, and so OBP) | `statcast_sprint_speed` | PB04.3 |
| Age feature for aging curves | FanGraphs `Age` column (already present), or Lahman `people()` birth year | PB02.4, PB09.10 |
