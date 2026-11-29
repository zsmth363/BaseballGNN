# 02 — Data fetching (`src/baseball_gnn/data/fetch.py`, `src/baseball_gnn/data/sources.py`)

## Index
- 02.1 Module setup and side effects
- 02.2 `main(min_pa=MIN_PA, min_ip=MIN_IP, seasons=SEASONS)`
- 02.3 Disabled Statcast download
- 02.4 Outputs and where other raw files come from
- 02.5 History: FanGraphs, qualified-only tables, the 403
- 02.6 Data sources and column provenance (`sources.py`)
- 02.7 Validation against the old FanGraphs data

---

## 02.1 Module setup and side effects

On import, `fetch.py` calls `pybaseball.cache.enable()`, which caches the two bWAR downloads [PB08].
It also sets `write_path = DATA_DIR` [01.1] and `SEASONS = range(2015, 2026)`. Nothing else runs at import time.

## 02.2 `main(min_pa=MIN_PA, min_ip=MIN_IP, seasons=SEASONS)`

**Returns:** `None`. Entry point: `baseball-gnn fetch [--min-pa N] [--min-ip N]` [09.2]. Takes about 25 s for 2015–2025.

1. `bwar_tables()`: the two Baseball-Reference bWAR files (all seasons at once) [02.6].
2. For every season: `batting_table(season, bwar_bat)` and `pitching_table(season, bwar_pitch)`. Each makes
   one MLB Stats API request and one Baseball Savant request.
3. Keeps the **player pool**: batters with `PA >= min_pa`, pitchers with `IP >= min_ip` (defaults `config.MIN_PA` / `MIN_IP` = 50 [01.2]).
   It also keeps only the `BATTING_FIELDS` / `PITCHING_FIELDS` columns, in config order.
4. Only after every season downloads does it write `data/{season}_batting_data.csv` and
   `data/{season}_pitching_data.csv` and print the counts. If any request fails, it raises `RuntimeError`
   and writes nothing.

FanGraphs is no longer used [02.5]. The raw files carry the **MLBAM `ID`** directly, so preprocessing
needs no ID lookup [03.3].

## 02.3 Disabled Statcast download

A commented-out loop calls `pb.statcast(f"{season}-01-01", f"{season}-12-31")` per season and saves
to `{season}_pitch_data.csv`. It pulls spring training and postseason games too [PB03.1].

## 02.4 Outputs and where other raw files come from

`data/` (gitignored) contains, for 2015–2025:

| File | Produced by | Contents |
|---|---|---|
| `{season}_batting_data.csv` | `fetch.main` | `BATTING_FIELDS` for batters with PA ≥ 50 (414–567 per season) |
| `{season}_pitching_data.csv` | `fetch.main` | `PITCHING_FIELDS` for pitchers with IP ≥ 50 (81 in 2020, 328–357 otherwise) |
| `{season}_pitch_data.csv` | earlier Statcast download (see 02.3) | pitch-by-pitch Statcast rows; needs `pitcher`, `batter`, `game_pk`, `at_bat_number`, `pitch_number`, `events` |
| `_qualified_backup/` | manual copy, 2026-11-29 | the old FanGraphs qualified-only raw tables (`raw/`) and `gnn_data_long/` [02.5] |

`ID_MAP_DIR` is created here, but nothing writes to it anymore. The `id_maps/` files came from an earlier version of the code.

## 02.5 History: FanGraphs, qualified-only tables, the 403

Until 2026-11-29, `fetch` used `pybaseball.batting_stats` / `pitching_stats` (FanGraphs). The tables then in `data/`
had been downloaded without `qual`, so they held **qualified players only** (≈502 PA / 162 IP, about 130–145 batters
and 40–75 pitchers per season) [PB11.3]. Re-fetching with `qual=50` failed: FanGraphs returns HTTP 403 to pybaseball's
scraper, and its JSON API sits behind a CAPTCHA. So `fetch` was rebuilt on public MLB sources [02.6]. Every
result recorded before that date in [10] and [11] is on the old qualified FanGraphs data.

## 02.6 Data sources and column provenance (`sources.py`)

No API key is needed for any source. All three use MLBAM player IDs.

| Source | Function | Request | Columns |
|---|---|---|---|
| **MLB Stats API** | `statsapi_season(season, group)` | `statsapi.mlb.com/api/v1/stats?stats=season&group=hitting\|pitching&gameType=R&playerPool=ALL` | Batting: `Age, G, AB, PA, H, 2B, 3B, HR, R, RBI, BB, IBB, SO, HBP, SF, SH, GDP, SB, CS, Pitches`. Pitching: `Age, W, L, G, GS, GF, CG, ShO, SV, BS, HLD, IP, TBF, AB, H, R, ER, HR, BB, IBB, HBP, WP, BK, SO, SF, Pitches, Strikes`. One combined row per player (traded players are not split); regular season only |
| **Baseball Savant** | `savant_season(season, kind, fields)` | `baseballsavant.mlb.com/leaderboard/custom?type=batter\|pitcher&min=1&selections=...&csv=true` | `wOBA, xwOBA, xBA, xSLG` (+`xOBP`, `SprintSpeed`, `Balls`, `Strikes` for batters; `xERA` and pitch arsenal `FF/SI/FC/SL/CU/CH/FS` `%` and `v` for pitchers), plate discipline `O-Swing%, Z-Swing%, Swing%, O-Contact%, Z-Contact%, Zone%, Edge%, Meatball%, F-Strike%`, batted ball `GB, FB, LD, PU` and `%`, `Pull%, Cent%, Oppo%, EV, LA, SweetSpot%, Barrel%, HardHit%`. Savant's 0–100 percentages are divided by 100 |
| **Baseball-Reference bWAR** | `bwar_tables()` | `pybaseball.bwar_bat/bwar_pitch(return_all=True)` [PB05.3]: `war_daily_{bat,pitch}.txt` | Batting: `WAR, WAA, RAA, RAR, Rep, Bat, BsR, Fld, Pos` (stints summed), `OPS+` (PA-weighted). Pitching: `WAR, WAA, RAA, RAR, RA, xRA` (summed), `ERA+` (IP-weighted) |

**Derived in `batting_table` / `pitching_table`:**
- Batting: `1B`; `AVG, OBP, SLG, OPS, ISO, BABIP` computed exactly from counts (so `OBP` is not rounded);
  `BB%, K%, BB/K, TTO%, GO/AO`; `SwStr%` = swinging strikes / pitches; `Contact%` = 1 − whiff%; `GB/FB`, `HR/FB` (from Savant counts).
- Pitching: `IP` = outs / 3 (**true innings**, not FanGraphs' 50.1 = 50⅓ notation); `ERA`, `K/9, BB/9, HR/9, H/9, K/BB, AVG, OBP, WHIP, BABIP, K%, BB%, K-BB%, TTO%`;
  `LOB%` = (H+BB+HBP−R)/(H+BB+HBP−1.4·HR); `kwERA` = 5.40 − 12·(SO−BB)/TBF;
  `FIP` and `xFIP` use league constants from **all** pitchers that season (cFIP = lgERA − lg(13HR+3(BB+HBP)−2SO)/lgIP, and lg HR/FB from Savant fly balls); `E-F` = ERA − FIP.

**Not available** compared with the old FanGraphs features: wRC+, wRAA, wRC, WPA, WPA/LI, Clutch, Spd (replaced by
`SprintSpeed`), Soft/Med/Hard% (replaced by EV-based stats), IFH/BU/BUH, and the pitch types *seen* by batters
(Savant only has arsenals for pitchers). Pitching also lost SIERA, RS, and RS/9.

**Blanks:** pitch types a pitcher doesn't throw, plus a few `GB/FB`, `HR/FB` (no fly balls), and `SprintSpeed` cells.
Preprocessing fills them [03.5].

## 02.7 Validation against the old FanGraphs data (2023, players in both)

- Batting (134 qualified hitters): `PA, AB, H, HR, BB, SO, HBP, SF, SB, Age` identical; `OBP, AVG, BABIP, wOBA` identical
  to 3 decimals; plate-discipline and batted-ball stats r = 0.975–0.997 (Statcast vs. FanGraphs' own definitions).
  bWAR vs fWAR r = 0.93; `Bat` 0.99, `Pos` 0.99, `BsR` 0.85.
- Pitching (44 qualified pitchers): `IP` identical after converting thirds notation; `SO, BB, HR, TBF, W, SV` identical;
  `ERA, FIP, LOB%, K%, WHIP, E-F` within 0.005. `kwERA` r = 1.000 but with a constant offset (FanGraphs scales its constant to the league).
  bWAR vs fWAR r = 0.74, because bWAR is based on runs allowed and fWAR on FIP.
- Pool sizes agree between the Stats API and Savant (2023: 542 batters with PA ≥ 50, 357 pitchers with IP ≥ 50).
