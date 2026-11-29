# PB05 — Baseball-Reference (`datasources/bref.py` and the bref modules)

## Index
- PB05.1 `BRefSession` rate limiting
- PB05.2 League stats by date range / season (`batting_stats_range`, `batting_stats_bref`, pitching equivalents)
- PB05.3 bWAR tables (`bwar_bat`, `bwar_pitch`)
- PB05.4 Team season stats (`team_batting_bref`, `team_pitching_bref`, `team_fielding_bref`)
- PB05.5 Standings, schedules, game logs
- PB05.6 Player splits (`get_splits`)
- PB05.7 Amateur draft

---

## PB05.1 `BRefSession`

A `Singleton` [PB09.11] that every bref module creates at import (`session = BRefSession()`), so all of
them share one throttle.

- `max_requests_per_minute=10`. Before each `get`, it sleeps until 6 s have passed since the last request.
  Baseball-Reference's stated limit is 20/min, but more than about 10/min triggers a **1-hour block**.
- Clone: `curl_cffi.requests.Session().get(url, impersonate="chrome")` + `raise_for_status()`. On any
  `RequestException` it prints `Error: ...` and **returns `-1`**, so the caller then fails on `.content` with an `AttributeError` [PB11.1].
- PyPI build (installed in BaseballGNN): plain `requests.Session().get`, with no impersonation and no status check [PB01.4].
- Multi-season loops (team stats, splits) pay 6 s per page.

## PB05.2 League stats by date range / season

| Function | Args | Notes |
|---|---|---|
| `batting_stats_range` | `start_dt=None, end_dt=None` | `leagues/daily.cgi?type=b`. **Year ≥ 2008** or `ValueError`. Adds `mlbID` from row links (MLBAM). Numeric columns: `Age, #days, G, PA, AB, R, H, 2B, 3B, HR, RBI, BB, IBB, SO, HBP, SH, SF, GDP, SB, CS, BA, OBP, SLG, OPS, mlbID` |
| `batting_stats_bref` | `season=None` | Mar 1 – Nov 30 of `season` (defaults to `most_recent_season()`). Cached. **Includes postseason games** |
| `pitching_stats_range` | `start_dt=None, end_dt=None` | `type=p`. Cached. `'---%'` becomes NaN. `Str, StL, StS, GB/FB, LD, PU` become fractions |
| `pitching_stats_bref` | `season=None` | Mar 1 – Nov 30. Not cached itself, but the range call is |

A player traded mid-range appears once per team (not combined). `Tm` holds the team(s) and `Lev` the level.

## PB05.3 bWAR tables

`bwar_bat(return_all=False)` / `bwar_pitch(return_all=False)` download `baseball-reference.com/data/war_daily_{bat,pitch}.txt`.
That is every player-stint in history. The default columns are:
- bat: `name_common, mlb_ID, player_ID, year_ID, team_ID, stint_ID, lg_ID, pitcher, G, PA, salary, runs_above_avg, runs_above_avg_off, runs_above_avg_def, WAR_rep, WAA, WAR`
- pitch: `name_common, mlb_ID, player_ID, year_ID, team_ID, stint_ID, lg_ID, G, GS, RA, xRA, BIP, BIP_perc, salary, ERA_plus, WAR_rep, WAA, WAA_adj, WAR`

`bwar_bat` is cached and `bwar_pitch` is not.

## PB05.4 Team season stats (bref)

`team_batting_bref(team, start_season, end_season=None)`, `team_pitching_bref(...)`, `team_fielding_bref(...)`:
one page per season (`teams/{TEAM}/{YEAR}.shtml`, or `{YEAR}-fielding.shtml`). Each returns per-player rows
with a `Year` column inserted at position 2 and `*`/`#` handedness markers stripped from names. Totals rows are dropped.
Fielding reads its table out of an HTML comment, converts `CS%` and `lgCS%` to fractions, and makes the other
columns numeric. All are cached. `team` uses bref abbreviations (`NYY`, `TBR`, `WSN`...).

## PB05.5 Standings, schedules, game logs

| Function | Args | Returns |
|---|---|---|
| `standings` | `season=None` | **list** of DataFrames, one per division (≥1969). Before 1969 the single league table is read from an HTML comment. 1981 uses the "overall" tables only. Seasons < 1876 raise |
| `schedule_and_record` | `season, team` | game-by-game results: `Date, Tm, Home_Away, Opp, W/L, R, RA, Inn, W-L, Rank, GB, Win, Loss, Save, Time, D/N, Attendance, cLI, Streak, Orig. Scheduled`. `Streak` becomes ±int. Future games get schedule columns only. Validates the season against `get_first_season(team)` [PB09.5] |
| `team_game_logs` | `season, team, log_type="batting"` | `teams/tgl.cgi`, table `players_standard_{batting,pitching}`. **MultiIndex columns** from `read_html`. `Home` is a bool |

## PB05.6 `get_splits(playerid, year=None, player_info=False, pitching_splits=False)`

`playerid` is the **bref ID** (`key_bbref`, e.g. `"troutmi01"`). `year=None` means career. The function scrapes
`players/split.fcgi` (tables are inside HTML comments) and returns a DataFrame indexed by
`(Split Type, Split)`, with an added `1B` column. "By Inning" is skipped.
- `pitching_splits=True` returns `(data, level_data)`. Adding `player_info=True` makes it `(data, info, level_data)`.
- `player_info=True` (batting) returns `(data, {'Position','Bats','Throws'})`.

Useful for platoon splits (vs RHP/LHP) when building handedness-aware matchup features.

## PB05.7 Amateur draft

- `amateur_draft(year, draft_round, keep_stats=True)`: one June regular-phase round.
- `amateur_draft_by_team(team, year, keep_stats=True)`: one franchise's whole draft.

Both use `pd.read_html`, drop bookkeeping columns, and strip the "(minors)" link text from `Name`.
`keep_stats=False` drops `WAR, G, AB, HR, BA, OPS, G.1, W, L, ERA, WHIP, SV`.
