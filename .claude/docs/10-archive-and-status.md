# 10 — Archive, known caveats, and status

## Index
- 10.1 `archive/` contents
- 10.2 Known modeling caveats
- 10.3 Current results
- 10.4 Open work / ideas
- 10.5 Batter feature experiment (current OBP, per-PA rates)

---

## 10.1 `archive/` contents

Kept for reference. Nothing imports these, and they are not part of the package.

| File | What it is |
|---|---|
| `baseball_GNN.py` | First prototype. Downloads one week of Statcast (2023-07-01..07) on run, builds a homogeneous pitcher+batter graph with 3 stats per node, and trains a 2-layer `GATConv` edge classifier (`BatterPitcherEdgeGNN`) to predict whether a pitch had an event. Reports AUC. Runs everything at module level. |
| `pitcherBatterDict.py` | Downloads the same week and builds `{(pitcher, batter): DataFrame}` of their pitches. Exploration script. |
| `pitch_data.py` | `PitchData(dataframe)` class stub: validates the input is a DataFrame and stores it as `.df`; `get_data_by_pitcher` is unimplemented. |
| `main.py` | Scratch script with a hardcoded OneDrive path. Not runnable as-is. |

The project write-up is `docs/GNNs_in_Baseball_Pitch_Sequencing___Milestone.pdf`.

## 10.2 Known modeling caveats

- **Target-season edges.** Season graphs use season *s+1* matchup edges [04.4] alongside season *s*
  features to predict season *s+1* OBP. Who-faced-whom in the target season is information you
  wouldn't have in advance. Edge OBP values aren't used by `SeasonOBPModel`, but the edge structure is.
- **Few labels.** The training graph labels only the last training season (83 batters) [04.3].
  The earlier seasons add edges but no targets.
- **Current-season OBP is excluded** from batter features (it was dropped to avoid leaking the old
  same-season target). It is now a legitimate predictor of next-season OBP, and it correlates more
  strongly with the target (r 0.51) than any current input [11.8].
- **The 2020 season (60 games) distorts counting stats.** Its batters average 228 PA vs. 619, and
  they form a separate cluster in the feature space [11.8]. Counting stats need per-PA or per-game
  normalization to be comparable across seasons.
- **Scaler fit includes zero-filled rows** for absent players [04.8], which skews the means and
  standard deviations.
- **File matching by substring** (`season in filename`). It's fine for 4-digit years, but fragile if
  filenames gain other numbers.
- **History:** before the bug-fix commits, the target was same-season AVG (computable exactly from
  H/AB in the features), and evaluation was unmasked. Results from before those fixes are not
  comparable.

## 10.3 Current results (default split, seed 42, 149 epochs, CPU)

| Metric | Value |
|---|---|
| Validation baseline MSE (predict train mean) | 0.00097 |
| Final train MSE | 0.0009 |
| Final validation MSE | 0.0013 |

The model **does not beat the mean baseline**. Validation loss levels off while training loss keeps
falling (overfitting). Permutation importance ranks pitch-velocity-faced features (`SLv`, `FBv`)
highly, which suggests noise rather than real signal.

## 10.4 Open work / ideas

- Use `baseball-gnn feature-pca` [11] to guide feature selection: plate discipline (BB/K, BB%,
  O-Swing%), value (wOBA, wRAA, WPA/LI), and power (ISO, HR/FB) carry the signal.
- ~~Add current-season OBP and per-PA rates~~ Done as config options [04.11]. They help, but not enough [10.5].
- **Fix the model and training setup first.** A one-variable linear regression beats the GNN by a
  wide margin on the same labels [10.5]. Candidates: far fewer parameters (hidden 64 + per-player
  embeddings on 83 labels), weight decay or dropout, early stopping on validation, and a linear or
  MLP baseline in `test` metrics so every run is compared against it.
- Label every training season (7x the labels) (each season *s* graph with an *s+1* target) instead of only the last.
- Use season *s* edges (or none) to remove target-season information.
- Regularization or early stopping against validation; fit the scaler on masked rows only.
- Edge-level training loop for the matchup models [05.3–05.4].
- Re-enable and fix the preprocessing writes [03.1] and the Statcast download [02.3] so data can be
  regenerated from scratch.

## 10.5 Batter feature experiment (current OBP, per-PA rates)

Run 2026-11-29 on the `batter-features` branch, default split, 149 epochs, seeds 42/1/2/3/4, compared with
`baseball-gnn compare` [09.8]. Run names are `base-*`, `obp-*`, `rates-*`, `both-*` under `runs/`;
the tables are in `analysis/feature_variants*.csv` (gitignored).

| Variant | Mean test MSE (± std) | vs. baseline (0.00089) | Seeds beating baseline |
|---|---|---|---|
| default (89 features) | 0.00156 ± 0.00064 | 1.76× | 0 / 5 |
| `--per-pa-rates` | 0.00139 ± 0.00060 | 1.57× | 1 / 5 |
| `--current-obp` | 0.00110 ± 0.00021 | 1.24× | 0 / 5 |
| both | **0.00108 ± 0.00020** | 1.22× | 0 / 5 |

- Current-season OBP lowers mean test MSE by about 30% and cuts the variation between seeds about 3×.
- Per-PA rates alone help a little and stay noisy. Combined with current OBP they add almost nothing,
  which is expected: 2020 is a training season, but only 2021 features feed the training labels [04.3].
- No variant reliably beats predicting the training mean. The one rates run that did (seed 3) is
  within seed noise.

**Reference (not a GNN):** an ordinary least-squares fit of next-season OBP on current-season OBP
alone, trained on the same 83 batters (2021 → 2022), gets test MSE **0.00061**, i.e. 0.69× the
baseline (slope 0.58: regression toward the mean). Pooled over 2015–2021 (585 batters) it gets
0.00068. The information is in the inputs; the GNN setup is what fails to use it [10.4].
