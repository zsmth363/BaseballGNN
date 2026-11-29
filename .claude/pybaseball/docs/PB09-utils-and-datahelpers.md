# PB09 — Utilities and data helpers (`utils.py`, `datahelpers/`, `enums/enum_base.py`)

## Index
- PB09.1 Date sanitizing: `validate_datestring`, `sanitize_date_range`, `sanitize_input`
- PB09.2 `date_range`, `statcast_date_range`, `STATCAST_VALID_DATES`
- PB09.3 `most_recent_season()`
- PB09.4 `split_request(start_dt, end_dt, player_id, url)`
- PB09.5 Team maps: `first_season_map`, `team_equivalents`, `get_first_season`
- PB09.6 Pitch and position codes: `norm_pitch_code`, `norm_positions`
- PB09.7 `flag_imputed_data(statcast_df)`
- PB09.8 `datahelpers/postprocessing.py`
- PB09.9 `datahelpers/column_mapper.py`
- PB09.10 `datahelpers/transform.py`, `datahelpers/statcast_utils.py`
- PB09.11 `Singleton`, `EnumBase`
- PB09.12 Small helpers: `get_zip_file`, `get_text_file`, `sanitize_statcast_columns`

---

## PB09.1 Date sanitizing

- `validate_datestring(s)` parses `"%Y-%m-%d"` to a `date` and raises `ValueError("Incorrect data format...")`.
- `sanitize_date_range(start, end)`: with both None it uses yesterday to today and prints a warning. With one None it
  copies the other. Then it validates both and swaps them if they are reversed. Returns `(date, date)`.
- `sanitize_input(start, end, player_id)`: requires `player_id` (else `ValueError`). Returns three **strings**.

## PB09.2 `date_range(start, stop, step=1, verbose=True)` / `statcast_date_range(start, stop, step, verbose=True)`

Both yield inclusive `(low, high)` date chunks of `step` days and skip the off-season.
- `date_range`: the season is Mar 15 – Nov 15 every year.
- `statcast_date_range`: uses `STATCAST_VALID_DATES[year]` (exact first and last game dates for **2008–2020**, e.g. 2020 = Jul 23 – Oct 27),
  and falls back to Mar 15 – Nov 15 for other years.

## PB09.3 `most_recent_season()`

`lru_cache`d. Runs `date_range` over the past 52 weeks and returns the year of the last in-season date.
That is the current year once Mar 15 has passed, otherwise last year. Used as the default season for bref functions.

## PB09.4 `split_request(start_dt, end_dt, player_id, url)`

Cached (`df_cache`). Loops in chunks of `timedelta(days=2190)` (the comment says "60 days", but the code uses
about 6 years). Each chunk is a `requests.get(url.format(start, end, id))` → `read_csv`, and the chunks are concatenated.
Prints "Gathering Player Data". Used by `statcast_batter` and `statcast_pitcher` [PB03.4].

## PB09.5 Team maps

- `first_season_map`: bref team code → first season (None = alias only), about 230 codes including Negro League teams.
- `team_equivalents`: list of sets of codes for the same franchise (`{'ANA','CAL','LAA'}`, `{'FLA','MIA'}`, `{'MON','WSN'}`, `{'TBD','TBR'}`, ...).
- `get_first_season(team, include_equivalents=True)`: earliest first season across the franchise's equivalent codes.

## PB09.6 Pitch and position codes

- `pitch_codes`: `FF, CU, CH, FC, EP, FO, KN, KC, SC, SI, SL, FS, FT, ST, SV, SIFT, CUKC, ALL`, with names
  (`4-Seamer, Curveball, Changeup, Cutter, Eephus, Forkball, Knuckleball, Knuckle-curve, Screwball, Sinker, Slider, Splitter, 2-Seamer, Sweeper, Slurve, ...`).
- `norm_pitch_code(pitch, to_word=False)` takes a code or a name (case-insensitive) and returns the code, or the name
  when `to_word=True`. `"all"` raises when no mapping exists.
- `norm_positions(pos, to_word=False, to_number=True)`: `"SS"`, `"shortstop"`, and `6` all give `"6"`. `"IF"` and `"OF"` stay
  as codes, and `"ALL"` gives `""`. The result is lowercased.

## PB09.7 `flag_imputed_data(statcast_df)`

Adds a `possible_imputation` bool to rows whose (`launch_speed`, `launch_angle`, `bb_type`) match one of
7 known TrackMan default values (e.g. 80.0 mph / 69° popup, 89.2 / 39 fly ball). These values come from
2015–2019 TrackMan data. Hawk-Eye (2020+) has none.

## PB09.8 `datahelpers/postprocessing.py`

| Function | Purpose |
|---|---|
| `try_parse(value, column_name, null_replacement=nan, known_percentages=None)` | per-cell typing for FanGraphs [PB02.6] |
| `try_parse_dataframe(df, parse_numerics=True, ...)` | whole-frame version: coalesce nulls, `to_numeric(downcast='signed')`, then percent or date detection based on the first non-null value in each string column |
| `coalesce_nulls(df, value)` | blank or `"null"` → value (in place) |
| `convert_numeric(df, cols)`, `convert_percentages(df, cols)`, `columns_except(df, cols)` | used by `team_fielding_bref` |
| `compute_pa(bat_df)` | `AB + BB + HBP + SH + SF` (NaN counts as 0) |
| `augment_lahman_batting(bat_df)` | adds `PA`, `1B`, `TB` |
| `augment_lahman_pitching(df)` | no-op |
| `aggregate_by_season(df)` | sums stints by `playerID, yearID` |
| `check_is_zero_one`, `check_greater_zero`, `check_between_zero_one` | `attrs` validators |

## PB09.9 `datahelpers/column_mapper.py`

`GenericColumnMapper.map_list(names)`: the first occurrence keeps its name, and later duplicates become `"name 2"`, `"name 3"`, and so on.
`BattingStatsColumnMapper` overrides this so the second `FB%` becomes **`FB% (Pitch)`** (fastball usage, as opposed to fly-ball rate).
That is the `FB% (Pitch)` column in BaseballGNN's batting CSVs.

## PB09.10 `transform.py`, `statcast_utils.py`

- `get_age(stats_df, people_df=None)` returns `playerID, yearID, age`, where age = `yearID - birthYear` (from Lahman `people()`).
- `get_primary_position(fielding_df)` returns the position with the most games per player-season → `primaryPos`.
- `add_spray_angle(df, adjusted=False)`: `spray_angle = atan((hc_x-125.42)/(198.27-hc_y))·180/π·0.75`. With `adjusted=True`
  it replaces that with `adj_spray_angle`, flipping the sign for left-handed batters so it measures pull vs. push.

## PB09.11 `Singleton`, `EnumBase`

- `Singleton.__new__` keeps one instance per class. Note that `__init__` still runs on every construction, so
  `BRefSession()` is re-initialized (its timer is reset) each time a module creates it at import.
- `EnumBase.values() / parse / safe_parse / safe_parse_by_value`: see [PB02.5].

## PB09.12 Small helpers

`get_zip_file(url)` → `ZipFile` in memory; `get_text_file(url)` → text (Retrosheet);
`sanitize_statcast_columns(df)` strips whitespace from column names.
