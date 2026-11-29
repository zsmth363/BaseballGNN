# pybaseball — reference guide for Claude

`pybaseball` is the third-party library BaseballGNN uses to download its raw data. It scrapes or
downloads from FanGraphs, Baseball Savant (Statcast), Baseball-Reference, the Chadwick Register,
the Lahman database, Retrosheet, and MLB.com, and returns pandas DataFrames.

- Local clone reviewed: `C:\Users\Zach\Repos\pybaseball` (upstream `https://github.com/jldbc/pybaseball`),
  HEAD `e588989`, `version.py` = `2.2.7`, MIT license
- BaseballGNN's `.venv` has **PyPI pybaseball 2.2.7**, which is **older than the local clone** even
  though both say 2.2.7. The differences matter for Baseball-Reference scraping **[PB01.4]**
- Python ≥ 3.8. Dependencies: numpy, pandas, beautifulsoup4, requests, lxml, pyarrow, pygithub,
  scipy, matplotlib, tqdm, attrs, curl_cffi (clone only)

## How to use these docs

This file sums up each part of the library and points to a detailed doc in
`.claude/pybaseball/docs/`. Every detailed doc opens with a numbered **Index**, and its section
headings carry those numbers. The numbers start with **PB** so they don't clash with the
BaseballGNN docs: **[PB03.2]** means "`pybaseball/docs/PB03-statcast-pitch-level.md`, section
PB03.2", and **[04.3]** still means the BaseballGNN doc `docs/04-hetero-dataset.md`.

| Doc | Covers |
|---|---|
| [PB01-package-overview.md](docs/PB01-package-overview.md) | layout, public API list, data sources, installed vs. clone, tests |
| [PB02-fangraphs.md](docs/PB02-fangraphs.md) | `batting_stats` / `pitching_stats` / `fielding_stats` / `team_*`, the FanGraphs table classes and enums |
| [PB03-statcast-pitch-level.md](docs/PB03-statcast-pitch-level.md) | `statcast`, `statcast_single_game`, `statcast_batter`, `statcast_pitcher`, `statcast_pitcher_spin` |
| [PB04-statcast-leaderboards.md](docs/PB04-statcast-leaderboards.md) | Savant season leaderboards: batter, pitcher, running, fielding |
| [PB05-baseball-reference.md](docs/PB05-baseball-reference.md) | `BRefSession` rate limit, bref league/team stats, bWAR, standings, schedules, game logs, splits, draft |
| [PB06-ids-and-lookups.md](docs/PB06-ids-and-lookups.md) | Chadwick register, `playerid_lookup`, `playerid_reverse_lookup`, team IDs |
| [PB07-lahman-retrosheet-mlb.md](docs/PB07-lahman-retrosheet-mlb.md) | Lahman tables, Retrosheet logs/rosters/events, `top_prospects` |
| [PB08-cache.md](docs/PB08-cache.md) | `pybaseball.cache`: enable, `df_cache`, records, expiry, on-disk layout |
| [PB09-utils-and-datahelpers.md](docs/PB09-utils-and-datahelpers.md) | `utils.py` (date ranges, team maps, pitch/position codes), `datahelpers/`, enum base |
| [PB10-analysis-and-plotting.md](docs/PB10-analysis-and-plotting.md) | Marcel projections, batted-ball trajectories, `plotting.py` |
| [PB11-caveats-and-gnn-usage.md](docs/PB11-caveats-and-gnn-usage.md) | bugs and gotchas found in the code, exactly how BaseballGNN calls pybaseball |

## Library layout

```
pybaseball/
  __init__.py            re-exports the public functions (list in [PB01.2])
  version.py             __version__ = "2.2.7"
  utils.py               date ranges, Statcast season dates, team/pitch/position maps, split_request
  cache/                 opt-in DataFrame cache (df_cache decorator)            -> [PB08]
  datasources/
    fangraphs.py         FangraphsDataTable + subclasses, fg_* fetch functions  -> [PB02]
    html_table_processor.py  generic lxml table scraper used by FanGraphs
    statcast.py          Savant CSV download + parse                            -> [PB03]
    bref.py              BRefSession (rate-limited, curl_cffi in the clone)     -> [PB05.1]
  enums/                 FanGraphs stat-column / league / month / position enums -> [PB02.5]
  datahelpers/           postprocessing (type parsing), column mapper, transforms -> [PB09]
  batting_leaders.py, pitching_leaders.py, fielding_leaders.py   aliases of fg_* fetchers
  team_batting.py, team_pitching.py, team_fielding.py            FanGraphs + bref team stats
  statcast*.py           pitch-level and leaderboard Savant functions           -> [PB03], [PB04]
  league_batting_stats.py, league_pitching_stats.py, standings.py, team_results.py,
  team_game_logs.py, split_stats.py, amateur_draft*.py           Baseball-Reference -> [PB05]
  playerid_lookup.py, teamid_lookup.py                           ID crosswalks    -> [PB06]
  lahman.py, retrosheet.py, top_prospects.py                     bulk databases   -> [PB07]
  analysis/              Marcel projections, batted-ball trajectory physics      -> [PB10]
  plotting.py            stadium, spraychart, strike zone, team scatter          -> [PB10.3]
  data/                  bundled CSVs: fangraphs_teams.csv, mlbstadiums.csv, mlb_url_team_ID.csv
tests/pybaseball/        unit tests (mocked HTTP); tests/integration/ hits live sites
docs/                    upstream per-function user docs (one .md per function)
```

## Section summaries

### Package overview → [PB01]
Everything public is a plain function re-exported from `pybaseball/__init__.py` **[PB01.2]**. Each
function hits one website **[PB01.3]**. Most functions take a season or a date range and return a
DataFrame. The PyPI build installed in BaseballGNN's venv differs from the clone in 21 source files: the
clone adds `curl_cffi` browser impersonation for Baseball-Reference, starter/reliever team pitching,
accent-insensitive name search, and date-safe cache keys **[PB01.4]**. Tests and the Makefile are in **[PB01.5]**.

### FanGraphs → [PB02]
`batting_stats`, `pitching_stats`, `fielding_stats`, `team_batting`, `team_pitching`, `team_fielding`
are aliases for `FangraphsDataTable.fetch` on different subclasses **[PB02.1–PB02.3]**. They scrape
the HTML table at `fangraphs.com/leaders-legacy.aspx`. `fetch(start_season, end_season=None, league='ALL', qual=None, split_seasons=True, stat_columns='ALL', ...)`
turns its arguments into URL query parameters. `qual=None` means FanGraphs' "qualified" threshold,
and an int is a minimum PA (batting) or IP (pitching) **[PB02.2]**. Player tables get an `IDfg` column
first (parsed from each row's link) and are sorted by WAR descending **[PB02.4]**. Cells are typed by
`try_parse`: percent strings become fractions (`"25.0%"` → `0.25`) **[PB02.6]**. `stat_columns` names come
from the `FangraphsBattingStats` / `FangraphsPitchingStats` / `FangraphsFieldingStats` enums **[PB02.5]**.

### Statcast pitch-level → [PB03]
`statcast(start_dt, end_dt, team=None, verbose=True, parallel=True)` downloads every pitch in a date
range from Baseball Savant's search CSV. It splits the range into **one-day** requests, skipping the
off-season (`STATCAST_VALID_DATES` through 2020, otherwise Mar 15 – Nov 15), and runs them in a thread pool **[PB03.1–PB03.2]**.
Each day is cached for 365 days when caching is on. `statcast_batter` / `statcast_pitcher(start_dt, end_dt, player_id)`
filter by MLBAM ID **[PB03.4]**. Output is one row per pitch, sorted newest first. The columns BaseballGNN
would need for matchup edges (`batter`, `pitcher`, `events`, `game_pk`, `at_bat_number`) are in **[PB03.6]**.

### Statcast leaderboards → [PB04]
Season-level Savant CSV leaderboards with one function per page: exit velocity/barrels, expected
stats, percentile ranks, pitch arsenals, bat tracking, run value (batter and pitcher) **[PB04.1–PB04.2]**,
sprint speed and running splits **[PB04.3]**, OAA, catch probability, jump, pop time, framing, and
fielding run value **[PB04.4]**. Several pitcher functions are not exported at top level **[PB04.2]**.

### Baseball-Reference → [PB05]
All bref scraping goes through the singleton `BRefSession`, throttled to **10 requests per minute**
(a 6-second gap) because bref bans faster clients for an hour **[PB05.1]**. Functions: `batting_stats_range`
/ `pitching_stats_range` (any date range from 2008, includes `mlbID`) and their per-season wrappers
`*_stats_bref` **[PB05.2]**; `bwar_bat` / `bwar_pitch` **[PB05.3]**; `team_*_bref` **[PB05.4]**;
`standings`, `schedule_and_record`, `team_game_logs` **[PB05.5]**; `get_splits` **[PB05.6]**; amateur draft **[PB05.7]**.

### IDs and lookups → [PB06]
`chadwick_register()` downloads the Chadwick Bureau register (zip from GitHub) and keeps MLB players
with `name_last, name_first, key_mlbam, key_retro, key_bbref, key_fangraphs, mlb_played_first/last` **[PB06.1]**.
`playerid_lookup(last, first=None, fuzzy=False, ignore_accents=False)` searches by name **[PB06.2]**.
`playerid_reverse_lookup(ids, key_type='mlbam'|'retro'|'bbref'|'fangraphs')` maps IDs to the other keys.
**BaseballGNN uses this to convert FanGraphs `IDfg` to MLBAM IDs** **[PB06.3]**. Team IDs: `team_ids`, `mlb_team_id` **[PB06.4]**.

### Lahman, Retrosheet, MLB.com → [PB07]
`lahman.*` returns each table of the Chadwick `baseballdatabank` repo (one function per table) **[PB07.1]**.
`retrosheet.*` returns game logs, schedules, rosters, park codes, and downloads raw event files.
It uses the GitHub API and reads `GH_TOKEN` **[PB07.2]**. `top_prospects` scrapes MLB.com **[PB07.3]**.

### Cache → [PB08]
Caching is **off by default**. `pybaseball.cache.enable()` turns it on and writes `cache_config.json`, so
the setting stays on across sessions **[PB08.1]**. `@cache.df_cache(expires=7)` keys on function name plus
arguments. Each entry is a `*.cache_record.json` plus a parquet file in `~/.pybaseball/cache`
(override with the `PYBASEBALL_CACHE` env var) **[PB08.2–PB08.4]**. Empty results are never cached. `purge()` deletes everything
and `flush()` deletes expired entries **[PB08.5]**.

### Utils and datahelpers → [PB09]
`utils.py`: date sanitizing (no dates means yesterday, swapped dates get reordered) **[PB09.1]**, `date_range` / `statcast_date_range`
**[PB09.2]**, `most_recent_season` **[PB09.3]**, `split_request` for per-player Statcast **[PB09.4]**, team first-season
and equivalence maps **[PB09.5]**, pitch and position code normalizers **[PB09.6]**, `flag_imputed_data` **[PB09.7]**.
`datahelpers/`: `postprocessing` type parsing **[PB09.8]**, column mapper **[PB09.9]**, `transform` (age, primary
position), `statcast_utils.add_spray_angle` **[PB09.10]**.

### Analysis and plotting → [PB10]
`MarcelProjectionsBatting` / `MarcelProjectionsPitching` build Tango's Marcel projections from Lahman data:
weights 5/4/3 (batting) or 3/2/1 (pitching), regression to the mean, and an age adjustment **[PB10.1]**.
`BattedBallTrajectory` is Alan Nathan's ball-flight model, solved with RK45 **[PB10.2]**. `plotting.py`
draws stadium outlines, spray charts, strike zones, and team scatter plots **[PB10.3]**.

### Caveats and BaseballGNN usage → [PB11]
Bugs found while reading: run-value leaderboards always raise, `player_search_list` breaks on
pandas ≥ 2, `statcast_pitcher` asserts instead of defaulting dates, and a few more **[PB11.1]**. BaseballGNN
calls only `cache.enable`, `batting_stats(season, qual=50)`, `pitching_stats(season, qual=50)`, and
`playerid_reverse_lookup(ids, key_type="fangraphs")`. The commented-out code also uses `statcast` **[PB11.2]**.
**The season CSVs in `data/` are qualified-only (PA ≥ ~502, IP ≥ ~162), not ≥ 50.** They were fetched without
`qual`, according to the pybaseball cache records. `preprocess` now enforces the 50 PA / 50 IP pool, but a re-fetch is blocked by a FanGraphs 403 [02.5]. That and other data-quality notes are in **[PB11.3]**.

## Quick reference

```python
import pybaseball as pb
pb.cache.enable()                                   # strongly recommended before Statcast pulls

bat = pb.batting_stats(2023, qual=50)               # FanGraphs, one row per player-season, IDfg first
pit = pb.pitching_stats(2015, 2023, qual=50)        # multi-season, split_seasons=True by default
ids = pb.playerid_reverse_lookup(bat.IDfg.tolist(), key_type="fangraphs")   # -> key_mlbam
sc  = pb.statcast("2023-04-01", "2023-04-07")       # every pitch; key columns in [PB03.6]
pb.playerid_lookup("judge", "aaron")                # name -> all IDs
pb.statcast_batter("2023-04-01", "2023-10-01", 592450)
```
