# PB04 — Statcast season leaderboards (`statcast_batter.py`, `statcast_pitcher.py`, `statcast_running.py`, `statcast_fielding.py`)

## Index
- PB04.1 Batter leaderboards
- PB04.2 Pitcher leaderboards
- PB04.3 Running
- PB04.4 Fielding and catching
- PB04.5 Shared behavior

---

All functions here fetch **one season** of a `baseballsavant.mlb.com/leaderboard/...&csv=true` page and
return it as a DataFrame. `"q"` means Savant's "qualified" threshold.

## PB04.1 Batter leaderboards

| Function | Args (defaults) | Savant page / content |
|---|---|---|
| `statcast_batter_exitvelo_barrels` | `year, minBBE="q"` | `leaderboard/statcast`: avg/max EV, LA, barrels, hard-hit% |
| `statcast_batter_expected_stats` | `year, minPA="q"` | `expected_statistics`: BA/xBA, SLG/xSLG, wOBA/xwOBA |
| `statcast_batter_percentile_ranks` | `year` | `percentile-rankings`: drops the null player 999999 |
| `statcast_batter_pitch_arsenal` | `year, minPA=25` | `pitch-arsenal-stats` (batter): outcomes by pitch type faced |
| `statcast_batter_bat_tracking` | `year, minSwings="q"` | `bat-tracking/swing-path-attack-angle` (2023+ data) |
| `statcast_batter_run_value` | `year` | `swing-take`, neutral leverage. **Always raises `KeyError`** [PB11.1] |

## PB04.2 Pitcher leaderboards

| Function | Args (defaults) | Notes |
|---|---|---|
| `statcast_pitcher_exitvelo_barrels` | `year, minBBE="q"` | contact allowed |
| `statcast_pitcher_expected_stats` | `year, minPA="q"` | wraps every exception in `KeyError` |
| `statcast_pitcher_pitch_arsenal` | `year, minP=250, arsenal_type="avg_speed"` | `arsenal_type` must be one of `avg_speed`, `n_` (usage share), `avg_spin` |
| `statcast_pitcher_arsenal_stats` | `year, minPA=25` | run value and whiff% per pitch, others per PA |
| `statcast_pitcher_percentile_ranks` | `year` | |
| `statcast_pitcher_spin_dir_comp` | `year, pitch_a="FF", pitch_b="CH", minP=100, pitcher_pov=True` | pitch names or codes, normalized by `norm_pitch_code(to_word=True)` [PB09.6] |
| `statcast_pitcher_run_value` | `year` | **always raises `KeyError`** [PB11.1] |
| `statcast_pitcher_pitch_movement`* | `year, minP="q", pitch_type="FF"` | *not exported |
| `statcast_pitcher_active_spin`* | `year, minP=250, _type="spin-based"` | *not exported. Falls back to `"observed"` when Savant redirects to HTML or returns empty |
| `statcast_pitcher_bat_tracking`* | `year, minSwings="q"` | *not exported |

## PB04.3 Running

| Function | Args | Notes |
|---|---|---|
| `statcast_sprint_speed` | `year, min_opp=10` | ft/s in the fastest 1-second window |
| `statcast_running_splits` | `year, min_opp=5, raw_splits=True` | 90-ft splits at 5-ft intervals; `raw_splits=False` returns percentiles instead of raw times |

## PB04.4 Fielding and catching

| Function | Args | Notes |
|---|---|---|
| `statcast_outs_above_average` | `year, pos, min_att="q", view="Fielder"` | `pos` given as number, code, or name. **Catchers rejected**. `view` ∈ Fielder/Pitcher/Fielding_Team/Batter/Batting_Team |
| `statcast_fielding_run_value` | `year, pos, min_inn=100` | catchers allowed |
| `statcast_outfield_directional_oaa` | `year, min_opp="q"` | six directions |
| `statcast_outfield_catch_prob` | `year, min_opp="q"` | star buckets |
| `statcast_outfielder_jump` | `year, min_att="q"` | two-star-or-harder plays |
| `statcast_catcher_poptime` | `year, min_2b_att=5, min_3b_att=0` | no 2020 data |
| `statcast_catcher_framing` | `year, min_called_p="q"` | drops the league-average row; **prints the whole frame** |

Position input goes through `norm_positions` [PB09.6]: `"SS"`, `"shortstop"`, and `6` all map to `"6"`, and `"IF"`/`"OF"` stay as codes.

## PB04.5 Shared behavior

- Every function is wrapped in `@cache.df_cache()` (7 days) [PB08].
- Pattern: `requests.get(url, timeout=None).content` → `pd.read_csv` → `sanitize_statcast_columns`.
  There is no status check, so a Savant error page either fails in `read_csv` or comes back as a malformed frame.
- Player IDs come back as `player_id` (MLBAM), and names as `"last_name, first_name"` or `player_name`, depending on the page.
