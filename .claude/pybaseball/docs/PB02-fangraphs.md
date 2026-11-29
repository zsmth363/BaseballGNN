# PB02 — FanGraphs (`datasources/fangraphs.py`, `*_leaders.py`, `team_*.py`)

## Index
- PB02.1 Public functions and the classes behind them
- PB02.2 `FangraphsDataTable.fetch(...)` arguments → URL parameters
- PB02.3 Table subclasses
- PB02.4 Output DataFrame shape, ID column, sort order
- PB02.5 Enums: stat columns, league, month, position
- PB02.6 HTML parsing and type coercion (`HTMLTableProcessor`, `try_parse`)
- PB02.7 Examples

---

## PB02.1 Public functions and the classes behind them

Each public name is the bound method `fetch` of a module-level instance. The `*_leaders.py` and `team_*.py`
files just alias them:

| Public name | Alias of | Class | Cached |
|---|---|---|---|
| `batting_stats` | `fg_batting_data` | `FangraphsBattingStatsTable` | yes (`df_cache`, 7 d) |
| `pitching_stats` | `fg_pitching_data` | `FangraphsPitchingStatsTable` | yes |
| `fielding_stats` | `fg_fielding_data` | `FangraphsFieldingStatsTable` | yes |
| `team_batting` | `fg_team_batting_data` | `FangraphsTeamBattingDataTable` | no |
| `team_pitching` | `fg_team_pitching_data` | `FangraphsTeamPitchingDataTable` | no |
| `team_pitching_starters` / `_relievers` | `fg_team_pitching_starters_data` / `_relievers_data` | subclasses with category `sta` / `rel` (clone only) | no |
| `team_fielding` | `fg_team_fielding_data` | `FangraphsTeamFieldingDataTable` | no |

## PB02.2 `fetch(start_season, end_season=None, league='ALL', ind=1, stat_columns='ALL', qual=None, split_seasons=True, month='ALL', on_active_roster=False, minimum_age=0, maximum_age=100, team='', _filter='', players='', position='ALL', max_results=1000000)`

GET `https://www.fangraphs.com/leaders-legacy.aspx` with these query parameters:

| Arg | URL param | Notes |
|---|---|---|
| `start_season` | `season1` | required; `ValueError` if None |
| `end_season` | `season` | defaults to `start_season` |
| `league` | `lg` | `FangraphsLeague`: `ALL, AL, NL, FL` + Negro leagues (`MNL, NNL, ECL, ANL, EWL, NSL, NN2, NAL`) |
| `qual` | `qual` | **`None` → `'y'` = FanGraphs "qualified"** (≈3.1 PA/team game for hitters, 1 IP/team game for pitchers). An int is a minimum **PA** (batting) or **IP** (pitching). `qual=0` includes everyone |
| `stat_columns` | `type` | `'ALL'` (default) or list of enum names [PB02.5]; serialized as `c,<ids>` |
| `split_seasons` | `ind` | `True` → one row per player-season. `False` → aggregate across the range. The docstring says the default is False, but the **real default is True** |
| `ind` | `ind` | deprecated. `ind=0` only takes effect when `split_seasons` is also True |
| `month` | `month` | `FangraphsMonth`: `ALL=0`, `MARCH/APRIL=4`, `MAY`…`AUGUST`, `SEPTEMBER/OCTOBER=9` |
| `on_active_roster` | `rost` | 0/1 |
| `minimum_age`, `maximum_age` | `age` | `"min,max"` |
| `team` | `team` | FanGraphs team ID string. Team tables send `"<team or 0>,ts"` (team totals) |
| `position` | `pos` | `FangraphsPositions`: `ALL, P, C, 1B, 2B, SS, 3B, RF, CF, LF, OF, DH, NP` |
| `_filter`, `players` | `filter`, `players` | passed through as raw strings |
| `max_results` | `page` | `"1_<max_results>"`, so everything comes back on one page |

Pipeline: `stat_list_from_str` → build params → `HTMLTableProcessor.get_tabular_data_from_options` →
`_postprocess` → `_validate` (no-op). An HTTP status > 399 raises `requests.exceptions.HTTPError`.

## PB02.3 Table subclasses

| Class | `STATS_CATEGORY` | Row ID column | `_postprocess` |
|---|---|---|---|
| `FangraphsBattingStatsTable` | `bat` | `IDfg` (from `playerid=` in row link) | sort by `WAR`, `OPS` desc; `BattingStatsColumnMapper` renames 2nd `FB%` → `FB% (Pitch)`; `KNOWN_PERCENTAGES=["GB/FB"]` |
| `FangraphsPitchingStatsTable` | `pit` | `IDfg` | moves `WAR` to column position 7, sort by `WAR`, `W` desc |
| `FangraphsFieldingStatsTable` | `fld` | `IDfg` | sort by `DEF` desc |
| `FangraphsTeamBattingDataTable` | `bat`, `TEAM_DATA=True` | `teamIDfg` (from `team=`) | none |
| `FangraphsTeamPitchingDataTable` | `pit`, team | `teamIDfg` | none |
| `FangraphsTeamFieldingDataTable` | `fld`, team | `teamIDfg` | none |

The default `GenericColumnMapper` renames duplicate headers to `"<name> 2"`, `"<name> 3"`, and so on [PB09.9].

## PB02.4 Output DataFrame

- One row per player (per season when `split_seasons=True`).
- **Column 0 is the ID** (`IDfg` for players, `teamIDfg` for teams), followed by the FanGraphs table
  headers in page order. With `stat_columns='ALL'` these are `Season, Name, Team, Age, G, AB, PA, H, 1B, 2B, 3B, HR, R, RBI, BB, IBB, SO, HBP, SF, SH, GDP, SB, CS, AVG, ...`
  (about 300 batting and 390 pitching enum members, though FanGraphs returns only those it still serves).
- Percentage columns (`BB%`, `K%`, `O-Swing%`, …) are **fractions** (0–1), not 0–100.
- Missing cells (`""`, `"null"`) become `NaN`. Numeric strings become int or float.
- `Team` is a FanGraphs abbreviation, or `"- - -"` for players traded mid-season (a combined row).

BaseballGNN's `BATTING_FIELDS` (91) and `PITCHING_FIELDS` (77) in `config.py` are subsets of these
columns, and `IDfg` comes first [01.2].

## PB02.5 Enums (`pybaseball/enums/`)

- `EnumBase.parse(value)` matches a member name first, then a case-insensitive value, and raises
  `ValueError` if neither matches. `safe_parse` returns None instead.
- `FangraphsStatsBase` (batting, pitching, fielding): `ALL()` returns every member ordered by numeric
  value, with `COMMON='c'` first. `NAME='0'`, `TEAM='1'`, `SEASON='2'` (and `POS='3'` for fielding) are
  "common" columns and are always included. Members have readable aliases (`HR` = `HOME_RUNS`,
  `SO` = `STRIKE_OUTS`, and so on).
- `stat_list_from_str(category, values)`: upper-cases names. `'ALL'` gives `ALL()`, and anything else is
  `parse`d one by one, so unknown names raise.
- `FangraphsStatsCategory`: `NONE, BATTING='bat', FIELDING='fld', PITCHING='pit', RELIEVERS='rel', STARTERS='sta'`.

## PB02.6 HTML parsing and type coercion

`HTMLTableProcessor` (`datasources/html_table_processor.py`):
- Table XPath `//table[@class="rgMasterTable"]`. Headings come from `thead//th[contains(@class,'rgHeader')]`
  with the first one (the row-number column) skipped. Cells are `td[position()>1]`.
- Every cell goes through `postprocessing.try_parse(value, column_name, known_percentages)` [PB09.8].
  Null regexes give NaN, `YYYY-MM-DD` strings give `datetime`, values ending in `%` (or in a column whose
  name ends in `%`) are divided by 100, a value containing `.` becomes float, otherwise int, otherwise the string is kept.
- When `row_id_func` is set, the ID column is inserted at position 0.

Because this parses the legacy page's HTML, a FanGraphs page redesign or bot blocking (HTTP 403)
breaks every FanGraphs function at once [PB11.1].

## PB02.7 Examples

```python
pb.batting_stats(2023)                                   # qualified hitters, all columns
pb.batting_stats(2015, 2025, qual=50)                    # PA ≥ 50, one row per player-season
pb.batting_stats(2023, stat_columns=["NAME","PA","OBP"]) # subset (common columns always included)
pb.pitching_stats(2023, qual=0, league="AL")
pb.team_batting(2023)                                    # 30 rows, teamIDfg first
pb.fielding_stats(2023, position="SS")
```
