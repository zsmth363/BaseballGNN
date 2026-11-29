# PB10 — Analysis and plotting (`analysis/`, `plotting.py`)

## Index
- PB10.1 Marcel projections (`analysis/projections`)
- PB10.2 Batted-ball trajectories (`analysis/trajectories`)
- PB10.3 Plotting (`plotting.py`)

---

## PB10.1 Marcel projections

```python
from pybaseball.analysis.projections import MarcelProjectionsBatting, MarcelProjectionsPitching
proj = MarcelProjectionsBatting()          # loads Lahman batting + fielding + people
proj.projections(2019)                     # DataFrame indexed by playerID, one column per metric
proj.metric_projection_detail("HR", 2019)  # intermediate components, for debugging
```

Marcel ("the minimal projection system that does anything reasonable", Tom Tango) projects season
`projected_season` from the 3 previous seasons:

| | Batting | Pitching |
|---|---|---|
| Data | Lahman `batting()` → `augment_lahman_batting` → `aggregate_by_season` | Lahman `pitching()` |
| Filter | removes players whose primary position is `P` | keeps only primary position `P` |
| Metrics | `1B, 2B, 3B, HR, BB, HBP, SB, CS, SO, SH, SF` | `H, HR, ER, BB, SO, HBP, R` |
| Playing time column | `PA` | `IPouts` |
| Season weights (most recent first) | 5, 4, 3 | 3, 2, 1 |
| Playing-time projection | `0.5·PT₋₁ + 0.1·PT₋₂ + 100` | `0.5·PT₋₁ + 0.1·PT₋₂ + 134` |
| Rate regression amount | 200 PA of league average | `75 + 105·(GS/G)` |
| Age adjustment | `1 + 0.006·(29−age)` if age < 29, `1/(1+0.003·(age−29))` if ≥ 29 | same formula |
| Inverted age adjustment for (`RECIPROCAL_AGE_METRICS`) | `SO, CS` | `H, HR, ER, BB, HBP, R` |

Final metric = rate projection × playing-time projection × age adjustment × rebaseline (league-level re-centering).
You can pass `stats_df` / `primary_pos_df` to the constructor to use other data (it must have the Lahman column names).

**Relevance to BaseballGNN:** a Marcel-style projected OBP, i.e. (H+BB+HBP)/(AB+BB+HBP+SF) from the projected
counts, is the standard non-ML baseline for next-season OBP. It is a stronger reference than the one-variable linear model in [12].
Note that it uses **Lahman** IDs and seasons, so it has to be joined through `people()` (`bbrefID`) or the Chadwick register.

## PB10.2 Batted-ball trajectories

`BattedBallTrajectory` (an `attrs` class) implements Alan Nathan's trajectory calculator.
- Attributes: initial position `x0=0, y0=2, z0=3` ft, `spin=2675`, `spin_phi=-18.5°`, `drag_strength`,
  `magnus_strength` ∈ [0, 1], and `BattedBallConstants`, `DragForceCoefficients`, `LiftForceCoefficients`,
  `EnvironmentalParameters` (air density from temperature, elevation, pressure, humidity).
- `get_trajectory(initial_speed_mph, launch_angle, launch_direction_angle, initial_spin_rpm, spin_angle, delta_time=0.01)`
  integrates with scipy `RK45` until `z < 0`. Returns a DataFrame with columns `t, x, y, z, vx, vy, vz` (ft, ft/s).
- `analysis/trajectories/utils.py`: `spin_components`, `unit_vector`. `unit_conversions.py`: `MPH_TO_FTS`, `FT_TO_M`, `RPM_TO_RAD_SEC`.

## PB10.3 Plotting (matplotlib)

| Function | Args | Notes |
|---|---|---|
| `plot_stadium(team, title=None, width=None, height=None, axis=None)` | key from `data/mlbstadiums.csv`: lowercase nickname (`"giants"`, `"red_sox"`, `"white_sox"`, `"indians"`, ...) or `"generic"` | outline in MLBAM hit coordinates, scaled by `STADIUM_SCALE` |
| `spraychart(data, team_stadium, title='', tooltips=None, size=100, colorby='events', legend_title='', width=500, height=500)` | Statcast frame with `hc_x`, `hc_y` | scatter over the stadium outline |
| `plot_strike_zone(data, title='', colorby='pitch_type', legend_title='', annotation='pitch_type', axis=None)` | Statcast frame with `plate_x`, `plate_z`, `sz_top`, `sz_bot` | pitch locations |
| `plot_bb_profile(df, parameter="launch_angle")` (not exported) | Statcast frame | overlaid histograms by `bb_type` |
| `plot_teams(data, x_axis, y_axis, title=None)` | FanGraphs team frame [PB02] | team scatter using logos from `docs/images/logos/<Team>.png` (falls back to the abbreviation as text) |

These draw with pyplot and return an `Axes` (or None). They don't follow BaseballGNN's `visualization.py`
convention of returning a `Figure` [08].
