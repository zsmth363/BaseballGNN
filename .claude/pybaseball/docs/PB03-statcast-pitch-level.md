# PB03 — Statcast pitch-level data (`statcast.py`, `statcast_batter.py`, `statcast_pitcher.py`, `datasources/statcast.py`)

## Index
- PB03.1 `statcast(start_dt=None, end_dt=None, team=None, verbose=True, parallel=True)`
- PB03.2 How large requests are split (`_handle_request`, `_small_request`)
- PB03.3 `statcast_single_game(game_pk)`
- PB03.4 `statcast_batter(...)` / `statcast_pitcher(...)` (per player)
- PB03.5 `statcast_pitcher_spin(...)` (spin metrics)
- PB03.6 Output columns used for matchup / OBP work
- PB03.7 CSV download and parsing (`datasources/statcast.py`)

---

## PB03.1 `statcast(start_dt=None, end_dt=None, team=None, verbose=True, parallel=True)`

Every pitch of every MLB game in a date range, from Baseball Savant's search CSV.

| Arg | Meaning |
|---|---|
| `start_dt`, `end_dt` | `"YYYY-MM-DD"`. With neither given, it uses yesterday to today and prints a warning. With one given, it fetches that single day. Swapped dates get reordered [PB09.1] |
| `team` | Savant team abbreviation (`"SEA"`, `"BOS"`, ...), which filters games involving that team |
| `verbose` | print progress and "skipping offseason" messages |
| `parallel` | `ThreadPoolExecutor` across days (threads rather than processes, so it works in notebooks) |

Returns a DataFrame sorted by `game_date, game_pk, at_bat_number, pitch_number` **descending**, with
`convert_dtypes()` nullable dtypes. Returns an empty DataFrame if no days have data (clone behavior [PB01.4]).

Game types requested: `hfGT=R|PO|S|` = **regular season, postseason, and spring training**. Spring
training rows can appear for March dates, so filter on `game_type == "R"` for regular season only.

## PB03.2 How large requests are split

- `_handle_request` builds `statcast_date_range(start, end, step=1)`, which means **one request per day** [PB09.2].
  Off-season days are skipped using `STATCAST_VALID_DATES` (exact season windows for 2008–2020).
  Other years use the Mar 15 – Nov 15 window.
- `_check_warning`: if the cache is disabled and the span is ≥ 42 days, it warns that you should call `pybaseball.cache.enable()`.
- `_small_request(start_dt, end_dt, team)` is wrapped in `@cache.df_cache(expires=365)`, so with caching
  on, each day is stored for a year and an interrupted season pull resumes where it stopped.
  It raises `StatcastException` if the CSV has an `error` column.
- A full season is about 190 daily requests and roughly 700k rows.

## PB03.3 `statcast_single_game(game_pk)`

One game by MLB `game_pk`, from `/statcast_search/csv?all=true&type=details&game_pk=...`. Returns **None**
(not an empty frame) if there is no data. Same sort order as PB03.1. Not cached.

## PB03.4 `statcast_batter(start_dt=None, end_dt=None, player_id=None)` / `statcast_pitcher(...)`

- `player_id` is the **MLBAM** ID (`key_mlbam` from [PB06]). A missing ID raises `ValueError` pointing to `playerid_lookup`.
- URL filters on `batters_lookup[]=` or `pitchers_lookup[]=`, with `player_type=batter` or `pitcher`, and the same game types as PB03.1.
- Fetched through `utils.split_request` [PB09.4], which splits into chunks of up to 2190 days (about 6 years)
  and is cached for 7 days.
- `statcast_batter` passes its arguments through `sanitize_input`, so None dates default to yesterday.
  `statcast_pitcher` throws away `sanitize_input`'s result and **asserts** that `start_dt` and `end_dt` are truthy,
  so it needs both dates [PB11.1].

## PB03.5 `statcast_pitcher_spin(start_dt=None, end_dt=None, player_id=None)` (not exported)

`from pybaseball.statcast_pitcher_spin import statcast_pitcher_spin`. Calls `statcast_pitcher`, then
estimates Magnus movement and spin from `release_extension, vx0, vy0, vz0, ax, ay, az, release_spin_rate`
using Alan Nathan's method (constants `K=.005383`, mound 60.5 ft, velocity measured at 50 ft).
It adds the columns **`Mx`, `Mz`, `phi`, `theta`** (the intermediate columns are computed and then dropped).
The helper functions `find_*` are each one step of the physics.

## PB03.6 Output columns used for matchup / OBP work

Savant returns roughly 90–120 columns depending on the season. The ones relevant to BaseballGNN's
pitcher→batter edges ([03.4]):

| Column | Meaning |
|---|---|
| `game_pk`, `game_date`, `game_type` | game ID, date, `R`/`F`/`D`/`L`/`W`/`S` (regular/series/spring) |
| `at_bat_number`, `pitch_number` | PA index within game; pitch index within PA |
| `batter`, `pitcher` | **MLBAM IDs** (same key as `key_mlbam`) |
| `player_name` | name of the batter for batter searches and the pitcher for pitcher searches (the default search is pitcher type) |
| `events` | **PA outcome, set only on the last pitch of a PA** (`single`, `double`, `triple`, `home_run`, `walk`, `intent_walk`, `hit_by_pitch`, `strikeout`, `field_out`, `sac_fly`, `sac_bunt`, `catcher_interf`, `field_error`, `force_out`, `grounded_into_double_play`, `fielders_choice`, ...). NaN on all other pitches |
| `description` | pitch-level result (`ball`, `called_strike`, `hit_into_play`, ...) |
| `stand`, `p_throws` | batter side, pitcher hand |
| `home_team`, `away_team`, `inning`, `inning_topbot`, `outs_when_up`, `balls`, `strikes`, `on_1b/2b/3b` | game state |
| `pitch_type`, `release_speed`, `release_spin_rate`, `pfx_x`, `pfx_z`, `plate_x`, `plate_z`, `zone` | pitch characteristics |
| `launch_speed`, `launch_angle`, `bb_type`, `hc_x`, `hc_y`, `estimated_woba_using_speedangle` | batted ball |
| `woba_value`, `woba_denom`, `babip_value`, `iso_value` | per-PA linear-weight values |

The official OBP formula is (H + BB + HBP) / (AB + BB + HBP + SF). In terms of `events`, the numerator is
`single, double, triple, home_run, walk, intent_walk, hit_by_pitch`. The denominator excludes
`sac_bunt` and `catcher_interf` but includes `sac_fly`. To get PAs, keep only rows where `events` is not null.

## PB03.7 CSV download and parsing

`datasources/statcast.get_statcast_data_from_csv_url(url)` is cached with `df_cache()`, prefixes
`https://baseballsavant.mlb.com`, and calls `requests.get(..., timeout=None)`. It then runs `pd.read_csv` and
`try_parse_dataframe(parse_numerics=False)` [PB09.8], which only turns string columns into percentages or dates.
The data is already numeric from `read_csv`. `utils.sanitize_statcast_columns` strips whitespace from headers (used by the leaderboards).
