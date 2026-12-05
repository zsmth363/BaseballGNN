# 10 — Archive, known caveats, and status

## Index
- 10.1 `archive/` contents
- 10.2 Known modeling caveats
- 10.3 Current results
- 10.4 Open work / ideas
- 10.5 Batter feature experiment (current OBP, per-PA rates)
- 10.6 Model setup experiment (regularization, early stopping, all-season labels)
- 10.7 Evaluation harness: 5 seeds, ridge reference, bootstrap intervals
- 10.8 Switch to MLB data sources and the PA/IP ≥ 50 pool (current data)
- 10.9 Re-tuning on the current data (sweep, 5-seed test comparison, new defaults)
- 10.10 Season-*s* edges and plate-appearance edge weights
- 10.11 Residual on ridge
- 10.12 Rolling-origin evaluation (test seasons 2019–2024)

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

- ~~**Target-season edges.**~~ Fixed in the default config (`data.edge_season = "current"`, [04.12, 10.10]). Graphs used to take season
  *s+1* matchup edges alongside season *s* features to predict season *s+1* OBP, which is information you wouldn't have in advance.
  Runs before 10.10 (and any config with `edge_season = "next"`) still do this. Edge OBP values aren't used by `SeasonOBPModel`, but the edge structure is.
- **Few labels** (fixed by `data.label_all_train_seasons`, on by default). The legacy training graph
  labels only the last training season (83 batters) [04.3].
- **Current-season OBP is excluded** from batter features (it was dropped to avoid leaking the old
  same-season target). It is now a legitimate predictor of next-season OBP, and it correlates more
  strongly with the target (r 0.51) than any current input [11.8].
- **The 2020 season (60 games) distorts counting stats.** Its batters average 228 PA vs. 619, and
  they form a separate cluster in the feature space [11.8]. Counting stats need per-PA or per-game
  normalization to be comparable across seasons.
- ~~Scaler fit includes zero-filled rows~~ Fixed: scalers fit on present players only [04.8].
  Side effect: with a single fitting season, near-constant features (e.g. `Rep/PA`) explode on other
  seasons (|z| 32). `data.clip_z` (5 by default) guards against this.
- **Results 10.3–10.7 are on the old data**: FanGraphs features with a qualified-only pool (about 130–145 batters per
  season) [02.5]. The current data uses MLB sources with PA/IP ≥ 50 [02.6, 10.8]. Numbers from the two are not comparable.
- **Fixed thresholds in 2020.** With IP ≥ 50 in a 60-game season, only 81 pitchers make the 2020 pool (vs. about 340
  in other seasons), and the 2020 graph has 6k edges vs. 50–65k. Scaling the minimums by season length would fix this.
- **File matching by substring** (`season in filename`). It's fine for 4-digit years, but fragile if
  filenames gain other numbers.
- **History:** before the bug-fix commits, the target was same-season AVG (computable exactly from
  H/AB in the features), and evaluation was unmasked. Results from before those fixes are not
  comparable.

## 10.3 Results before the model-setup fixes (default split, seed 42, 149 epochs, CPU)

| Metric | Value |
|---|---|
| Validation baseline MSE (predict train mean) | 0.00097 |
| Final train MSE | 0.0009 |
| Final validation MSE | 0.0013 |

This was the original setup. See 10.6 for the current setup, which does beat the mean baseline. The original model **did not beat the mean baseline**. Validation loss levels off while training loss keeps
falling (overfitting). Permutation importance ranks pitch-velocity-faced features (`SLv`, `FBv`)
highly, which suggests noise rather than real signal.

## 10.4 Open work / ideas

- Use `baseball-gnn feature-pca` [11] to guide feature selection: plate discipline (BB/K, BB%,
  O-Swing%), value (wOBA, wRAA, WPA/LI), and power (ISO, HR/FB) carry the signal.
- ~~Add current-season OBP and per-PA rates~~ Done as config options [04.11]. They help, but not enough [10.5].
- ~~Fix the model and training setup~~ Done [10.6]. The GNN now beats the mean baseline and ties
  the linear reference.
- ~~Evaluation harness (more seeds, ridge reference, bootstrap)~~ Done [10.7, 12].
- **Plan to beat the references**, one branch each: (1) `residual-obp`: prediction = a + b·current
  OBP + GNN correction, initialized at the linear fit; (2) `edge-season`: build graphs from season
  *s* edges so no target-season information leaks [10.2]; (3) `pa-weighting`: weight the loss by
  next-season PA. Success = pooled CI upper bound below 0 vs. both references, with season-*s* edges.
- ~~Evaluate on more than one test season (rolling origin)~~ Done [12.9, 10.12]; intervals are ~4× narrower. 84 test batters
  give ±0.00012 [10.7].
- Tune the MLP variant (it was still improving at 1000 epochs).
- ~~Label every training season~~ Done (`data.label_all_train_seasons`).
- Use season *s* edges (or none) to remove target-season information.
- ~~Regularization, early stopping, scaler fit on present rows~~ Done [10.6].
- Edge-level training loop for the matchup models [05.3–05.4].
- ~~Re-enable the preprocessing writes; PA/IP ≥ 50 pool; new data sources~~ Done [03.7, 02.6, 10.8].
- ~~Re-tune on the new data~~ Done [10.9]. The MLP and the 1-layer GNN significantly beat linear, tie ridge, and tie each other.
- **Beat ridge / show graph value.** Ideas: add `xOBP`-style features; ~~residual-on-ridge model~~ done, ties ridge, the correction is tiny [10.11]; ~~use season-*s* edges; weight edges by PA~~ done, no gain [10.10];
  scale the 2020 minimums [10.2]. Rerun `feature-pca` [11] on the new features and save it to `analysis/`.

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

## 10.6 Model setup experiment (regularization, early stopping, all-season labels)

Run 2026-11-29 on the `model-setup` branch, with both feature options on, seeds 42/1/2. Defaults
were **chosen on mean validation MSE**. Test is reported, not used for selection. Run names are
`tune-*` (no clipping) and `clip-*` (`clip_z = 5`) under `runs/`; tables are in
`analysis/model_setup*.csv`. "New training" = all-season labels (585), AdamW lr 1e-3, up to 1000
epochs, early stopping (patience 50, best weights kept).

| Setup | Val MSE (± std) | Test MSE (± std) | Test vs. mean baseline | Beats linear (seeds) |
|---|---|---|---|---|
| legacy: 2 layers, h64, emb16, lr 1e-4, 149 epochs, last-season labels, clip 5 | 0.00291 ± 0.00059 | 0.00326 | 3.67× (baseline 0.00089) | 0 / 3 |
| legacy, last-season labels, new training, h16, clip 5 | 0.00106 ± 0.00028 | 0.00097 | 1.09× (baseline 0.00089) | 0 / 3 |
| new training, h64 + emb16, no dropout or weight decay | 0.00106 ± 0.00008 | 0.00111 | 1.09× | 0 / 3 |
| new training, 0 layers (MLP, no graph), h16 | 0.00171 ± 0.00078 | 0.00175 | 1.71× | 0 / 3 |
| new training, 1 layer, h16 | 0.00080 ± 0.00002 | 0.00093 | 0.90× | 0 / 3 |
| new training, 2 layers, h16, emb8, clip 5 | **0.00072** ± 0.00009 | 0.00089 ± 0.00022 | 0.87× | 0 / 3 |
| **new training, 2 layers, h16, no emb, dropout 0.2, wd 1e-2, clip 5 (default)** | **0.00073** ± 0.00008 | **0.00071** ± 0.00005 | **0.69×** | 1 / 3 |
| new training, 2 layers, h32, dropout 0.3, wd 1e-1, clip 5 | 0.00075 ± 0.00005 | 0.00069 ± 0.00001 | 0.67× | 0 / 3 |

The mean baseline is 0.00102 with all-season labels and 0.00089 with last-season labels (the train
mean differs). The linear reference is 0.00068 and 0.00061 respectively.

- **Labeling every training season matters most.** With last-season labels only, even the
  regularized model can't beat the mean baseline.
- **Small and regularized beats large.** h64 + embeddings without regularization is 1.5× worse on
  validation.
- The top three setups are within one standard deviation on validation. The default (no
  embeddings) was picked as the simplest of the three. Embeddings also tie a model to one player-ID
  mapping.
- **Message passing helps in this setup:** 2 layers beat 1, and 1 beats the MLP. The MLP was still
  improving at 1000 epochs (best epochs 517–989), so it is undertuned. Treat "graph helps" as
  provisional.
- Clipping (`clip_z`) changes nothing for the all-season setups (max |z| ≈ 5). It fixes the
  single-season ones: last-season test MSE went from 0.0195 to 0.00097, and legacy validation from 0.25 to 0.0029.
- **Status:** the GNN beats predicting the mean (0.69×), but only **ties** the one-variable linear
  reference (0.00071 vs. 0.00068). It doesn't yet extract value beyond current-season OBP.

## 10.7 Evaluation harness: 5 seeds, ridge reference, bootstrap intervals

Run 2026-11-29 on the `eval-harness` branch: `baseball-gnn pipeline --seeds 42 1 2 3 4 --name default`
with the default config. Runs are `runs/default-s*`. The new module and metrics are in [12].

| Model | Val MSE | Test MSE | Test vs. mean baseline (0.00102) |
|---|---|---|---|
| GNN default (5 seeds, mean ± std) | 0.00072 ± 0.00008 | 0.00069 ± 0.00005 | 0.67× |
| linear (current OBP only) | 0.00074 | 0.00068 | 0.66× |
| ridge (all batter features, alpha ≈ 204) | **0.00058** | 0.00068 | 0.66× |

Pooled paired bootstrap over 84 test batters × 5 seeds (GNN MSE − reference MSE, 95% CI):

| Reference | Diff | CI | Significant? |
|---|---|---|---|
| linear | +0.00001 | [−0.00010, +0.00014] | no |
| ridge | +0.00001 | [−0.00011, +0.00014] | no |

- Seed 42 reproduces `clip-l2h16-s42` [10.6] exactly. 3 of 5 seeds beat each reference on the point
  estimate, but the pooled difference is zero within noise. **The GNN ties both references.**
- **Ridge is the reference to beat.** On validation it is clearly the best model (0.00058, vs.
  0.00072 for the GNN). On test it only ties linear. Validation and test (one season each) disagree
  by more than the model differences, which is another sign the single test season is noisy.
- **The test set is small.** With 84 batters, the interval half-width is ≈ 0.00012 (≈ 17% of MSE).
  To be significantly better, a model needs a test MSE near 0.00056. Evaluating over several test
  seasons would narrow this.

## 10.8 Switch to MLB data sources and the PA/IP ≥ 50 pool (current data)

On 2026-11-29 (branch `mlb-data-sources`), `fetch` was rebuilt on the MLB Stats API, Baseball Savant, and bWAR [02.6].
FanGraphs is blocked [02.5]. The pool is now PA ≥ 50 / IP ≥ 50 [03.7]: about 540 batters and 340 pitchers per season,
with 2,800 / 423 / 420 labeled train / val / test batters (previously 585 / ~83 / 84). The features changed too
(78 batter / 97 pitcher columns), so earlier results are not comparable.

First single-seed checks (seed 42, default split, test season 2023 → target 2024, 420 test batters; runs `runs/mlbsrc-*`):

| Run | Test MSE | Mean baseline | linear | ridge | 95% CI vs linear | 95% CI vs ridge |
|---|---|---|---|---|---|---|
| default config (2 layers, h16, lr 1e-3) | 0.00254 | 0.00173 | 0.00149 | **0.00125** | [+0.00075, +0.00137] | [+0.00101, +0.00158] |
| `--lr 1e-2` | 0.00169 | | | | [+0.00000, +0.00041] | [+0.00026, +0.00063] |
| `--num-layers 0 --lr 1e-2` (MLP) | **0.00131** | | | | **[−0.00030, −0.00004]** | [−0.00002, +0.00015] |

- MSEs are about 2× the old ones because low-PA batters have noisier next-season OBP. Note how strong ridge is (0.72× the mean baseline).
- The default config **underfits**: at the best epoch (73), training loss 0.0056 is still above validation loss 0.0029.
  Early stopping ends the run while the model is still converging from its starting point.
- With lr 1e-2, the **MLP significantly beats the linear reference** and ties ridge on one seed. The 2-layer GNN still
  trails ridge. The graph hasn't shown value yet, and re-tuning with multiple seeds is the next step [10.4].
- The intervals are about 2.5× narrower relative to MSE than with 84 test batters.
- Feature check (`feature-pca`, train seasons 2015–2021, smoke test only; not saved to `analysis/`): the top correlations with next-season OBP are
  `xOBP` (r 0.548), `xwOBA` (0.528), `wOBA` (0.51), `OPS+` (0.50), and current `OBP` (0.533). xOBP is the first input that beats current OBP.

## 10.9 Re-tuning on the current data (2026-11-29, branch `retune-mlb-data`)

Selection used **validation MSE only** (season 2022, 423 batters), mean over seeds 42/1/2. The test season was touched only in
the final comparison. Runs are `runs/tune-L*` and `runs/final-*`. (The older `runs/tune-l2h16*`, `tune-mlp`, `tune-big`,
`tune-legacy` are from the old FanGraphs data.) Reference val MSE: ridge 0.00129, linear 0.00153, mean 0.00180.

**Stage 1: learning rate × layers** (hidden 16, dropout 0.2, wd 1e-2, patience 100):

| layers (rows) / lr (columns) | 3e-3 | 1e-2 | 3e-2 |
|---|---|---|---|
| 0 (MLP) | 0.00134 ± 0.00001 | 0.00133 ± 0.00004 | **0.00132 ± 0.00003** |
| 1 | 0.00144 ± 0.00002 | 0.00142 ± 0.00002 | **0.00135 ± 0.00002** |
| 2 | 0.00185 ± 0.00028 | 0.00159 ± 0.00012 | 0.00161 ± 0.00018 |

**Stage 2: width, dropout, weight decay** around the two leaders. Nothing improved: MLP h32 0.00134, h64 0.00139,
h64 + dropout 0.4 0.00133, wd 0.1 0.00134. 1-layer h32 0.00143, h64 + dropout 0.4 0.00137, wd 0.1 0.00137, lr 1e-1 0.00180 (diverges).
Both model types sit at about 0.00133–0.00137.

**Final: 5 seeds, test season 2023 → 2024, 420 batters** (mean baseline 0.00173, linear 0.00149, ridge 0.00125):

| Model | Val MSE | Test MSE | vs mean | Δ vs linear [95% CI] | Δ vs ridge [95% CI] |
|---|---|---|---|---|---|
| MLP (0 layers, h16, lr 1e-2) `final-mlp` | 0.00133 ± 0.00004 | **0.00130 ± 0.00004** | 0.75× | **−0.00018 [−0.00030, −0.00007]** | +0.00005 [−0.00001, +0.00011] |
| GNN (1 layer, h16, lr 3e-2) `final-gnn1` | 0.00137 ± 0.00003 | 0.00134 ± 0.00003 | 0.78× | **−0.00015 [−0.00026, −0.00003]** | +0.00009 [+0.00000, +0.00018] |

- **Both significantly beat the linear reference** (current OBP only) on all 5 seeds. That never happened on the old data [10.7].
- **Neither beats ridge.** The MLP ties it, and the GNN is slightly worse (its CI just reaches 0). Even a 5-seed MLP ensemble
  (0.00127) ties ridge: Δ +0.00002 [−0.00003, +0.00007].
- **No evidence the graph helps:** GNN − MLP = +0.00004 [−0.00003, +0.00011] (pooled over GNN seeds against the seed-averaged MLP error).
  Deeper graphs (2 layers) are clearly worse and less stable with 50–65k edges per season.
- **New defaults** in `configs/default.toml`: `num_layers = 1`, `lr = 3e-2`, `patience = 100` (the best GNN). `baseball-gnn pipeline`
  with defaults reproduces `final-gnn1-s42` exactly (test 0.00131). The old default (2 layers, lr 1e-3) did worse than the mean on this data.

## 10.10 Season-*s* edges and plate-appearance edge weights (2026-11-29, branch `edge-season-weights`)

New options [04.12]: `data.edge_season` (`"next"` = season *s+1* matchups, legacy; `"current"` = season *s*) and `data.edge_weight`
(`"none"`; `"pa"` = PA-weighted mean over neighbors via `GraphConv`). Edge files gained a `pa` column [03.4]. With the old settings,
the code reproduces `final-gnn1-s42` exactly.

**Validation** (3 seeds, hidden 16, patience 100; runs `runs/tune-L*-{next,cur}-*`). MLP reference 0.00133, ridge 0.00129:

| Variant | lr | Val MSE |
|---|---|---|
| 1 layer, next, none (= 10.9 GNN) | 3e-2 | 0.00135 ± 0.00002 |
| 1 layer, current, pa | 3e-2 | 0.00137 ± 0.00002 |
| 1 layer, next, pa | 3e-2 | 0.00138 ± 0.00000 |
| 1 layer, current, none | 3e-2 | 0.00138 ± 0.00001 |
| 1 layer, next, pa | 1e-2 | 0.00144 ± 0.00005 |
| 1 layer, current, pa | 1e-2 | 0.00149 ± 0.00001 |
| 2 layers, current, pa | 1e-2 | 0.00158 ± 0.00007 |
| 2 layers, current, none | 1e-2 | 0.00166 ± 0.00015 |

**Test, 5 seeds**, 1 layer, current, pa (`final-gnn1-cur-pa`): **0.00131 ± 0.00004** (0.76× mean baseline).
- vs linear −0.00017 [−0.00030, −0.00005], **significant**; vs ridge +0.00006 [−0.00003, +0.00015], tie.
- vs MLP +0.00001 [−0.00007, +0.00009], tie; vs `final-gnn1` (next-season edges, unweighted) −0.00003 [−0.00008, +0.00003], tie.

Conclusions:
- **Removing the target-season leakage costs nothing measurable.** The next-season edges weren't what the GNN relied on.
- **PA weighting barely matters** for 1 layer. It helps 2 layers somewhat (0.00166 → 0.00158, steadier across seeds), but 2 layers are still clearly worse.
- **The graph still adds nothing over the MLP**, with or without these changes.
- **New defaults:** `edge_season = "current"`, `edge_weight = "pa"` (no leakage, same accuracy). Default `pipeline` reproduces `final-gnn1-cur-pa-s42` exactly.

## 10.11 Residual on ridge (2026-12-04, branch `residual-on-ridge`)

New option `model.residual_on = "ridge"` (`--residual-on ridge`) [05.2, 12.8]: prediction = ridge reference prediction + network
output, with the last layer zero-initialized so training starts exactly at ridge. Any value the graph adds would then show up
directly as an improvement over ridge. Other settings are the defaults (current edges, PA weights, hidden 16, dropout 0.2, wd 1e-2, patience 100).

**Validation** (3 seeds; runs `runs/tune-res-*`). Ridge val 0.00129; plain 1-layer GNN 0.00137, plain MLP 0.00133:

| Layers | lr 1e-3 | lr 3e-3 | lr 1e-2 | lr 3e-2 |
|---|---|---|---|---|
| 0 (MLP) | 0.00127 | **0.00126** | 0.00127 | 0.00128 |
| 1 (GNN) | 0.00128 | **0.00126** | 0.00128 | 0.00128 |

Best epochs are 6–47: the correction starts overfitting almost immediately, so early stopping keeps a model close to ridge.

**Test, 5 seeds, lr 3e-3** (`final-res-L1`, `final-res-L0`):

| Model | Test MSE | vs linear | vs ridge (0.00125) |
|---|---|---|---|
| Residual GNN (1 layer) | 0.00126 ± 0.00003 | −0.00023 [−0.00034, −0.00012], significant | +0.00001 [−0.00002, +0.00003], tie |
| Residual MLP | 0.00126 ± 0.00003 | −0.00023 [−0.00034, −0.00011], significant | +0.00001 [−0.00002, +0.00005], tie |
| Plain GNN (10.10) | 0.00131 ± 0.00004 | −0.00017, significant | +0.00006, tie |

- Residual GNN vs residual MLP: −0.000005 [−0.000033, +0.000022], tie. Residual GNN vs plain GNN: −0.000056 [−0.000145, +0.000033], tie.
- The learned correction is small: mean |prediction − ridge| = 0.0024 OBP, against a ridge residual std of 0.035.

Conclusions:
- **Starting from ridge removes the GNN's gap to ridge** (+0.00006 → +0.00001) and narrows the interval, but **nothing beats ridge**.
- **The graph still adds nothing**: with or without message passing the correction is the same size and accuracy.
- Neither the batter features (via the MLP) nor the season-*s* matchup graph hold signal for next-season OBP that a linear
  model on the batter features misses, at this data size. The default stays `residual_on = "none"`; the residual model is essentially ridge.

## 10.12 Rolling-origin evaluation (2026-12-05, branch `rolling-origin`)

`baseball-gnn rolling` [12.9], test seasons 2019–2024 (train 2015..*T*−2, validate *T*−1, test *T*), 5 seeds each, 2,396 test
batter-seasons. Variants: plain GNN (default config, lr 3e-2), plain MLP (0 layers, lr 1e-2), residual GNN and residual MLP
(`residual_on = "ridge"`, lr 3e-3). Runs `runs/roll-{gnn,mlp,res-gnn,res-mlp}-T*-s*`; tables in `analysis/rolling/rolling_*.csv`.

**Test MSE per season** (mean over 5 seeds):

| Test season (target) | n | Plain GNN | Plain MLP | Residual GNN | Residual MLP | Ridge | Linear |
|---|---|---|---|---|---|---|---|
| 2019 (2020, short) | 367 | 0.00255 | 0.00247 | 0.00242 | 0.00240 | 0.00243 | 0.00252 |
| 2020 (short) | 359 | **0.01363** | 0.00161 | 0.00160 | 0.00162 | 0.00156 | 0.00178 |
| 2021 (val 2020) | 414 | **0.00448** | 0.00162 | 0.00169 | 0.00169 | 0.00158 | 0.00173 |
| 2022 | 423 | 0.00141 | 0.00135 | 0.00130 | 0.00130 | 0.00135 | 0.00153 |
| 2023 | 420 | 0.00131 | 0.00130 | 0.00126 | 0.00126 | 0.00125 | 0.00149 |
| 2024 | 413 | 0.00135 | 0.00125 | 0.00124 | 0.00124 | 0.00124 | 0.00141 |

**Pooled** (bootstrap stratified by season): ridge 0.00155, linear 0.00173.

| Model | MSE | vs linear | vs ridge |
|---|---|---|---|
| Residual GNN | 0.00157 | −0.00016 [−0.00022, −0.00010], significant | +0.00002 [−0.00000, +0.00004], tie |
| Residual MLP | 0.00157 | −0.00016 [−0.00022, −0.00010], significant | +0.00002 [−0.00000, +0.00003], tie |
| Plain MLP | 0.00158 | −0.00014 [−0.00021, −0.00008], significant | +0.00003 [−0.00001, +0.00008], tie |
| Plain GNN | 0.00392 | +0.00219, worse | +0.00237 [+0.00027, +0.00612], **significantly worse** |

Pairwise: residual GNN vs residual MLP −0.000002 [−0.00002, +0.00002], tie; vs plain MLP −0.00002 [−0.00005, +0.00002], tie;
vs plain GNN −0.00235, significant.

Conclusions:
- **The plain GNN is unstable around 2020.** Seeds blow up on the 2020 test season (seed 42: 0.0487, ~30× ridge; seeds 2, 3: ~0.0076)
  and when 2020 is the validation season (2021 fold, seed 42 stopped at epoch 2 with 0.0158). The 2020 graph is unusual (60 games,
  81 pitchers in the pool), and the plain MLP is stable on the same folds, so the failure comes from message passing on an
  atypical graph. On 2022–2024 the plain GNN is still the worst of the four.
- **Nothing beats ridge** across six seasons. Intervals are ~4× narrower than with one season (±0.00002 vs ±0.00009), so any gain
  over ridge larger than about 0.00004 (≈3%) would have shown.
- **The graph adds nothing**: residual GNN and residual MLP are identical to within 0.00002.
- The residual models are the safest neural option (never far from ridge), but ridge itself is as good and simpler.
