# PB07 — Lahman, Retrosheet, MLB.com (`lahman.py`, `retrosheet.py`, `top_prospects.py`)

## Index
- PB07.1 Lahman database
- PB07.2 Retrosheet
- PB07.3 `top_prospects(teamName=None, playerType=None)`

---

## PB07.1 Lahman database

Source: `github.com/chadwickbureau/baseballdatabank/archive/master.zip` (root folder `baseballdatabank-master`).

- `get_lahman_zip()`: if `<cache_dir>/baseballdatabank-master/` exists, it uses the extracted files.
  Otherwise it downloads the zip once per process and keeps it in memory (`_handle`).
- `download_lahman()` extracts the zip into the cache dir, so later sessions work offline.
- `_get_file(path, quotechar="'")` → `pd.read_csv`. **Not** wrapped in `df_cache`.

| Function | File | Function | File |
|---|---|---|---|
| `people()` / `master()` | core/People.csv | `batting()` | core/Batting.csv |
| `pitching()` | core/Pitching.csv | `fielding()` | core/Fielding.csv |
| `appearances()` | core/Appearances.csv | `teams_core()` | core/Teams.csv |
| `teams_upstream()` | upstream/Teams.csv | `teams_franchises()` | core/TeamsFranchises.csv |
| `teams_half()` | core/TeamsHalf.csv | `parks()` | core/Parks.csv |
| `batting_post()`, `pitching_post()`, `fielding_post()` | core/*Post.csv | `fielding_of()`, `fielding_of_split()` | core/FieldingOF*.csv |
| `all_star_full()` | core/AllstarFull.csv | `home_games()` | core/HomeGames.csv |
| `managers()`, `managers_half()` | core/Managers*.csv | `series_post()` | core/SeriesPost.csv |
| `awards_players()`, `awards_managers()`, `awards_share_*()` | contrib/Awards*.csv | `hall_of_fame()` | contrib/HallOfFame.csv |
| `salaries()` | contrib/Salaries.csv | `college_playing()`, `schools()` | contrib/*.csv (`schools` uses `quotechar='"'`) |

Lahman rows are per **stint** (`playerID, yearID, stint, teamID`). `datahelpers.postprocessing.aggregate_by_season`
sums them per season [PB09.8]. Note: the upstream baseballdatabank repo is not always current with the
latest season.

## PB07.2 Retrosheet

All functions read from the `chadwickbureau/retrosheet` GitHub mirror. Most first list the season folder through
PyGithub (`Github(GH_TOKEN)`, where the env var `GH_TOKEN` is optional), so unauthenticated use hits GitHub's 60-requests/hour limit.

| Function | Returns |
|---|---|
| `season_game_logs(season)` | one row per game, 161 named columns (`gamelog_columns`): scores, line scores, team batting/pitching totals, umpires, managers, W/L/S pitchers, starting lineups |
| `world_series_logs()`, `all_star_game_logs()`, `wild_card_logs()`, `division_series_logs()`, `lcs_logs()` | same format, all years |
| `schedules(season)` | original schedule, with postponements |
| `park_codes()` | `park_id, name, nickname, city, state, open, close, league, notes` |
| `rosters(season)` | every team's `.ROS`: `player_id, last_name, first_name, bats, throws, team, position` |
| `events(season, type='regular', export_dir='.')` | **downloads** raw `.EVA/.EVN` (or postseason/ASG) event files to disk. Does not parse them |

Retrosheet's license requires the attribution notice quoted at the top of `retrosheet.py`.
Event files are the play-by-play source for pre-Statcast matchups (back to 1910s), if BaseballGNN ever needs
pitcher–batter edges older than 2008. They would need an external parser such as Chadwick `cwevent`.

## PB07.3 `top_prospects(teamName=None, playerType=None)`

Scrapes `mlb.com/prospects/stats/top-prospects`, or a team page when given a name (via `mlb_team_id`, which
expects no spaces). `playerType` ∈ `"batters"`, `"pitchers"`, None (both concatenated and sorted by `Rk`).
Drops `Tm` and `Unnamed` columns. Cached.
