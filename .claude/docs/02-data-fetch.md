# 02 — Data fetching (`src/baseball_gnn/data/fetch.py`)

## Index
- 02.1 Module setup and side effects
- 02.2 `main()`
- 02.3 Disabled Statcast download
- 02.4 Outputs and where other raw files come from

---

## 02.1 Module setup and side effects

On import:
- `pybaseball.cache.enable()` is called (pybaseball caches HTTP responses on disk).
- `write_path = DATA_DIR` [01.1].

Nothing else runs at import time. Directories are created inside `main()`.

## 02.2 `main()`

**Arguments:** none. **Returns:** `None`.

1. Creates `DATA_DIR` and `ID_MAP_DIR` if missing.
2. For each season 2015 through 2025 (inclusive):
   - `pb.pitching_stats(season, qual=50)` → `data/{season}_pitching_data.csv`
   - `pb.batting_stats(season, qual=50)` → `data/{season}_batting_data.csv`

`qual=50` is pybaseball's qualification threshold (minimum IP for pitchers and PA for batters).
These are full FanGraphs tables with every column; the subset used as features is chosen later
from `config.PITCHING_FIELDS` / `BATTING_FIELDS` [01.2]. FanGraphs IDs are in column `IDfg`.

Entry point: `python scripts/fetch_data.py`. This hits the network and is slow.

## 02.3 Disabled Statcast download

A commented-out loop calls `pb.statcast(f"{season}-01-01", f"{season}-12-31")` per season. As
written, it would save to `{season}_batting_data.csv` and overwrite the batting tables, so fix the
filename (should be `{season}_pitch_data.csv`) before re-enabling.

## 02.4 Outputs and where other raw files come from

`data/` (gitignored) currently contains, for 2015–2025:

| File | Produced by | Contents |
|---|---|---|
| `{season}_pitching_data.csv` | `fetch.main` | FanGraphs season pitching stats |
| `{season}_batting_data.csv` | `fetch.main` | FanGraphs season batting stats |
| `{season}_pitch_data.csv` | earlier Statcast download (see 02.3) | pitch-by-pitch Statcast rows; needs `pitcher`, `batter`, `game_pk`, `at_bat_number`, `pitch_number`, `events` |

`ID_MAP_DIR` is created here, but nothing in the current code writes `id_maps/{season}_{batting,pitching}_ids.csv`.
Those files came from an earlier version of the code.
