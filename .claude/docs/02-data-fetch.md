# 02 — Data fetching (`src/baseball_gnn/data/fetch.py`)

## Index
- 02.1 Module setup and side effects
- 02.2 `main(min_pa=MIN_PA, min_ip=MIN_IP, seasons=SEASONS)`
- 02.3 Disabled Statcast download
- 02.4 Outputs and where other raw files come from
- 02.5 FanGraphs 403 (current blocker)

---

## 02.1 Module setup and side effects

On import:
- `pybaseball.cache.enable()` is called (pybaseball caches HTTP responses on disk, [PB08]).
- `write_path = DATA_DIR` [01.1]; `SEASONS = range(2015, 2026)`.

Nothing else runs at import time. Directories are created inside `main()`.

## 02.2 `main(min_pa=MIN_PA, min_ip=MIN_IP, seasons=SEASONS)`

**Returns:** `None`. Entry point: `baseball-gnn fetch [--min-pa N] [--min-ip N]` [09.2].

1. Creates `DATA_DIR` and `ID_MAP_DIR` if missing.
2. For every season, **downloads first**:
   - `pb.pitching_stats(season, qual=min_ip)` (pitchers with IP ≥ `min_ip`)
   - `pb.batting_stats(season, qual=min_pa)` (batters with PA ≥ `min_pa`)
3. Only after every download succeeds does it write `data/{season}_pitching_data.csv` and
   `data/{season}_batting_data.csv`, and print the row counts. A failure part-way leaves `data/` untouched,
   so the seasons can't end up fetched under different minimums.

The defaults come from `config.MIN_PA` / `config.MIN_IP` (both 50) [01.2]. `qual` must always be passed:
pybaseball's `qual=None` means FanGraphs' *qualified* players only (≈502 PA / 162 IP) [PB02.2].
These are full FanGraphs tables with every column. The subset used as features is chosen later
from `config.PITCHING_FIELDS` / `BATTING_FIELDS` [01.2]. FanGraphs IDs are in column `IDfg`.
Preprocessing applies the same minimums again, so the pool doesn't depend on the download [03.7].

## 02.3 Disabled Statcast download

A commented-out loop calls `pb.statcast(f"{season}-01-01", f"{season}-12-31")` per season and saves
to `{season}_pitch_data.csv`. It pulls spring training and postseason games too [PB03.1].

## 02.4 Outputs and where other raw files come from

`data/` (gitignored) contains, for 2015–2025:

| File | Produced by | Contents |
|---|---|---|
| `{season}_pitching_data.csv` | `fetch.main` | FanGraphs season pitching stats |
| `{season}_batting_data.csv` | `fetch.main` | FanGraphs season batting stats |
| `{season}_pitch_data.csv` | earlier Statcast download (see 02.3) | pitch-by-pitch Statcast rows; needs `pitcher`, `batter`, `game_pk`, `at_bat_number`, `pitch_number`, `events` |
| `_qualified_backup/` | manual copy, 2026-11-29 | the qualified-only raw tables and `gnn_data_long/` from before the pool change [02.5] |

`ID_MAP_DIR` is created here, but nothing in the current code writes `id_maps/{season}_{batting,pitching}_ids.csv`.
Those files came from an earlier version of the code.

## 02.5 FanGraphs 403 (current blocker)

The batting/pitching tables currently in `data/` are **qualified-only** (PA ≥ ~502, IP ≥ ~162; 2020: 186 PA / 60 IP).
They were downloaded without `qual`, according to the pybaseball cache records [PB11.3]. Re-fetching with the
PA/IP minimums is needed to get the intended pool. As of 2026-11-29, FanGraphs answers pybaseball's
`leaders-legacy.aspx` scraper with **HTTP 403**, so `baseball-gnn fetch` stops with a `RuntimeError` and writes
nothing. Until the raw tables are replaced, `preprocess` warns that the pool is smaller than intended.
Options are in [PB11.1] #12.
