# PB01 — Package overview

## Index
- PB01.1 Install, version, dependencies
- PB01.2 Public API (everything exported from `pybaseball/__init__.py`)
- PB01.3 Data source per function family
- PB01.4 Installed PyPI build vs. local clone
- PB01.5 Tests, Makefile, scripts

---

## PB01.1 Install, version, dependencies

| Item | Value |
|---|---|
| Local clone | `C:\Users\Zach\Repos\pybaseball`, HEAD `e588989` ("BR URLs updated to https...") |
| Version string | `pybaseball/version.py`: `__version__ = "2.2.7"` (read by `setup.py`) |
| Python | 3.8–3.11 per classifiers. BaseballGNN runs it on 3.12 without problems |
| Runtime deps | `numpy>=1.13`, `pandas>=1.0.3`, `beautifulsoup4>=4.4`, `requests>=2.18.1`, `lxml>=4.2.1`, `pyarrow>=1.0.1` (parquet cache), `pygithub>=1.51` (Retrosheet), `scipy>=1.4` (RK45 trajectories), `matplotlib>=2.0`, `tqdm>=4.50`, `attrs>=20.3`, `curl_cffi>=0.10` (clone only, bref) |
| Test extras | `pip install -e .[test]` adds pytest, mypy, pytest-cov, pytest-xdist, types-requests |
| Bundled data | `pybaseball/data/fangraphs_teams.csv`, `mlbstadiums.csv`, `mlb_url_team_ID.csv` (clone only) |

To use the clone in BaseballGNN instead of the PyPI build, run `pip install -e C:\Users\Zach\Repos\pybaseball`
in `.venv` **[PB01.4]**.

## PB01.2 Public API

Everything below can be imported as `pybaseball.<name>`. The doc reference says where each one is covered.

| Group | Functions | Doc |
|---|---|---|
| FanGraphs leaderboards | `batting_stats`, `pitching_stats`, `fielding_stats` | PB02 |
| FanGraphs team | `team_batting`, `team_pitching`, `team_pitching_starters`, `team_pitching_relievers`, `team_fielding` | PB02 |
| FanGraphs raw | `fg_batting_data`, `fg_pitching_data`, `fg_team_batting_data`, `fg_team_fielding_data`, `fg_team_pitching_data`, `fg_team_pitching_starters_data`, `fg_team_pitching_relievers_data` | PB02 |
| Statcast pitch-level | `statcast`, `statcast_single_game`, `statcast_batter`, `statcast_pitcher` | PB03 |
| Statcast batter boards | `statcast_batter_exitvelo_barrels`, `statcast_batter_expected_stats`, `statcast_batter_percentile_ranks`, `statcast_batter_pitch_arsenal`, `statcast_batter_bat_tracking`, `statcast_batter_run_value` | PB04.1 |
| Statcast pitcher boards | `statcast_pitcher_exitvelo_barrels`, `statcast_pitcher_expected_stats`, `statcast_pitcher_pitch_arsenal`, `statcast_pitcher_arsenal_stats`, `statcast_pitcher_percentile_ranks`, `statcast_pitcher_spin_dir_comp`, `statcast_pitcher_run_value` | PB04.2 |
| Statcast running | `statcast_sprint_speed`, `statcast_running_splits` | PB04.3 |
| Statcast fielding | `statcast_outs_above_average`, `statcast_outfield_directional_oaa`, `statcast_outfield_catch_prob`, `statcast_outfielder_jump`, `statcast_catcher_poptime`, `statcast_catcher_framing`, `statcast_fielding_run_value` | PB04.4 |
| Baseball-Reference | `batting_stats_bref`, `batting_stats_range`, `bwar_bat`, `pitching_stats_bref`, `pitching_stats_range`, `bwar_pitch`, `standings`, `schedule_and_record`, `team_batting_bref`, `team_pitching_bref`, `team_fielding_bref`, `team_game_logs`, `get_splits`, `amateur_draft`, `amateur_draft_by_team` | PB05 |
| IDs | `playerid_lookup`, `playerid_reverse_lookup`, `player_search_list`, `chadwick_register`, `team_ids`, `fangraphs_teams` (alias of `team_ids`) | PB06 |
| Lahman | `parks`, `all_star_full`, `appearances`, `awards_managers`, `awards_players`, `awards_share_managers`, `awards_share_players`, `batting`, `batting_post`, `college_playing`, `fielding`, `fielding_of`, `fielding_of_split`, `fielding_post`, `hall_of_fame`, `home_games`, `managers`, `managers_half`, `master`, `people`, `pitching`, `pitching_post`, `salaries`, `schools`, `series_post`, `teams_core`, `teams_upstream`, `teams_franchises`, `teams_half`, `download_lahman` | PB07.1 |
| Retrosheet | `season_game_logs`, `world_series_logs`, `all_star_game_logs`, `wild_card_logs`, `division_series_logs`, `lcs_logs`, `schedules`, `park_codes`, `rosters`, `events` | PB07.2 |
| MLB.com | `top_prospects` | PB07.3 |
| Plotting | `plot_stadium`, `spraychart`, `plot_teams`, `plot_strike_zone` | PB10.3 |
| Modules | `pybaseball.cache` (PB08), `pybaseball.utils` (PB09) | |

**Not re-exported**, so import them from their module: `statcast_pitcher_spin.statcast_pitcher_spin`,
`statcast_pitcher.statcast_pitcher_pitch_movement`, `statcast_pitcher.statcast_pitcher_active_spin`,
`statcast_pitcher.statcast_pitcher_bat_tracking`, `plotting.plot_bb_profile`,
`teamid_lookup.mlb_team_id`, `split_stats.get_player_info`, `analysis.projections.*`,
`analysis.trajectories.*`, `datahelpers.statcast_utils.add_spray_angle`, `utils.flag_imputed_data`.

## PB01.3 Data source per function family

| Source | Access method | Used by |
|---|---|---|
| FanGraphs `leaders-legacy.aspx` | `requests.get` + lxml XPath over the `rgMasterTable` HTML table | PB02 |
| Baseball Savant `statcast_search/csv` | CSV download, one request per day (league-wide) or per ≤6-year span (player) | PB03 |
| Baseball Savant `/leaderboard/...?csv=true` | CSV download, one request | PB04 |
| Baseball-Reference | `BRefSession` (10 req/min, `curl_cffi` Chrome impersonation in clone) + BeautifulSoup / `pd.read_html` | PB05 |
| Chadwick Bureau `register` repo | zip of `people*.csv` from GitHub | PB06 |
| Chadwick `baseballdatabank` repo | zip from GitHub, or the extracted copy in the cache dir | PB07.1 |
| Chadwick `retrosheet` repo | raw.githubusercontent text + PyGithub directory listing | PB07.2 |
| MLB.com prospects | `pd.read_html` | PB07.3 |

Nothing needs an API key. Retrosheet can use `GH_TOKEN` to avoid GitHub API rate limits.

## PB01.4 Installed PyPI build vs. local clone

BaseballGNN's `.venv/Lib/site-packages/pybaseball` is the **PyPI 2.2.7 wheel**. Ignoring line endings,
it differs from the clone in 21 source files, and the clone also adds `data/mlb_url_team_ID.csv`. Relevant differences:

| Area | PyPI (installed) | Clone |
|---|---|---|
| `datasources/bref.py` | plain `requests.Session().get` | `curl_cffi` with `impersonate="chrome"` and `raise_for_status`. On error it prints and **returns `-1`** [PB11.1] |
| `datasources/fangraphs.py` | no starter/reliever tables | adds `FangraphsTeamPitchingStarters/RelieversDataTable` + `team_pitching_starters/relievers` |
| `playerid_lookup.py` | `search(last, first, fuzzy)` | adds `ignore_accents` + `normalize_accents` |
| `cache/cache.py` | dates in args go into the cache key as `date` objects | converts `date`/`datetime` args with `isoformat()` before keying |
| `statcast.py` | concatenates every daily frame | drops empty daily frames before concatenating, and returns an empty DataFrame if all are empty |
| others | — | https bref URLs, run-value / bat-tracking leaderboards, fielding run value, top prospects by team, etc. |

The FanGraphs batting/pitching fetch logic that BaseballGNN depends on is **the same** in both.

## PB01.5 Tests, Makefile, scripts

- `tests/pybaseball/`: unit tests with mocked HTTP responses (fixtures in `tests/pybaseball/data/`).
  `tests/integration/pybaseball/` hits the live sites.
- `make install` → `pip install -e .[test]`; `make test` → `pytest tests/pybaseball -n auto --doctest-modules --cov`;
  `make mypy`; `make generate-team-ids` regenerates `data/fangraphs_teams.csv` [PB06.4];
  `make validate-cache` runs `scripts/validate_cache.py`.
- Style: autopep8 / pylint with max line length 120 (`pyproject.toml`), mypy config in `mypy.ini`.
- Upstream user docs: `docs/<function>.md` (one per function, with examples). `EXAMPLES/` holds notebooks.
