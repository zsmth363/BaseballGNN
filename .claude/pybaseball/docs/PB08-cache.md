# PB08 — Cache (`pybaseball/cache/`)

## Index
- PB08.1 Turning it on and off; where config lives
- PB08.2 `CacheConfig`
- PB08.3 `@df_cache(expires=7)` decorator: keying and lookup
- PB08.4 `CacheRecord` and on-disk layout
- PB08.5 `purge()`, `flush()`
- PB08.6 Which functions are cached
- PB08.7 Gotchas

---

## PB08.1 Turning it on and off

```python
import pybaseball as pb
pb.cache.enable()     # sets enabled=True and writes cache_config.json, which persists across processes
pb.cache.disable()    # sets enabled=False and also persists it
pb.cache.config.cache_directory
```

At import, `config = autoload_cache()` reads `~/.pybaseball/cache/cache_config.json` if it exists.
So calling `enable()` once turns caching on for every later session on this machine until someone calls
`disable()`. On this machine the config currently says `{"enabled": true, "default_expiration": 7, "cache_type": "parquet"}`,
and BaseballGNN's `fetch.py` calls `pb.cache.enable()` at import.

## PB08.2 `CacheConfig` (singleton)

| Field | Default |
|---|---|
| `enabled` | False |
| `cache_directory` | env `PYBASEBALL_CACHE` or `~/.pybaseball/cache` |
| `default_expiration` | 7 days |
| `cache_type` | `'parquet'` (or `'csv'`) |

Note: `autoload_cache` always reads the config from the **default** dir, even when `PYBASEBALL_CACHE` is set.

## PB08.3 `@df_cache(expires=7)`

1. `_safe_get_func_data`: returns `{}` when disabled. Otherwise returns `{"func": name, "args": [...], "kwargs": {...}}`.
   The name comes from `get_func_name`: `ClassName.method` for bound methods (e.g. `FangraphsBattingStatsTable.fetch`),
   or `__qualname__`. A leading `self` (an `abc.ABC` instance) is removed from args. The clone also converts
   `date`/`datetime` args to ISO strings [PB01.4].
2. `_safe_load_func_cache`: globs `<dir>/<func>*.cache_record.json` and returns the first record that isn't expired and
   whose `func`, `args`, **and** `kwargs` are exactly equal.
3. On a miss it calls the function. The result is saved **only if `len(result) > 0`**.
4. Every cache error is swallowed, and on failure the function just runs uncached.

So the key depends on how a call is written: `batting_stats(2023, qual=50)` and `batting_stats(2023, 2023, qual=50)`
get separate entries, and so do `batting_stats(2023)` and `batting_stats(2023, qual=None)`.

## PB08.4 `CacheRecord` and on-disk layout

For each saved call:
- `<func><timestamp>.cache_record.json`: `{"func", "args", "kwargs", "expires": "YYYY-MM-DD", "dataframe": "<path>"}`
- `<func><timestamp>.parquet` (or `.csv`): the DataFrame

`expired` is true when `today > expires`. Expired records are ignored but stay on disk until `flush()`.

## PB08.5 `purge()`, `flush()`

- `purge()` deletes every record and its data file.
- `flush()` deletes only expired ones.

Neither touches `chadwick-register.csv` or the extracted Lahman folder, which `playerid_lookup` and `lahman` store in the same directory.

## PB08.6 Which functions are cached

| Expiry | Functions |
|---|---|
| 7 days | `batting_stats`, `pitching_stats`, `fielding_stats`, all Statcast leaderboards [PB04], `split_request` (per-player Statcast), `get_statcast_data_from_csv_url`, `chadwick_register`, `batting_stats_bref`, `pitching_stats_range`, `bwar_bat`, `team_*_bref`, `standings`, `schedule_and_record`, `team_game_logs`, `amateur_draft*`, `top_prospects` |
| 365 days | `statcast._small_request` (each day of `statcast()`) |
| not cached | `team_batting`/`team_pitching`/`team_fielding` (FanGraphs team), `batting_stats_range`, `pitching_stats_bref` (but calls cached range), `bwar_pitch`, `get_splits`, `statcast_single_game` (but its CSV fetch is), Lahman, Retrosheet |

## PB08.7 Gotchas

- The cache only helps within the expiry window. The FanGraphs entries on this machine (from the Dec 2025
  fetch) expired on 2025-12-09, so re-running `baseball-gnn fetch` will download again.
- Parquet needs consistent column dtypes, and mixed-type object columns can fail to save. That failure is silent and the call simply isn't cached.
- Because `statcast()` caches each day separately, a partly finished season pull resumes from where it stopped.
