# 11 — Feature analysis (`src/baseball_gnn/feature_analysis.py`)

## Index
- 11.1 Purpose and method
- 11.2 `build_feature_target_table(seasons, path=GNN_DATA_DIR)`
- 11.3 `run_pca(X, min_variance=1e-4)`
- 11.4 `pc_target_correlation(pca, scores, loadings, y)`
- 11.5 `feature_target_correlation(X, y, scores)`
- 11.6 `analyze(seasons, out_dir, top_n=20, n_pcs_plot=20, top_pcs=3, min_variance=1e-4, path=GNN_DATA_DIR)`
- 11.7 CLI and outputs
- 11.8 Findings (train seasons 2015–2021, **old FanGraphs features**; rerun on current data [10.8])

---

## 11.1 Purpose and method

This answers "which batter input features relate to the target (next-season OBP)?" PCA is
unsupervised and never sees the target, so the analysis:
1. standardizes the 89 batter features and fits PCA,
2. drops numerically degenerate components [11.3],
3. correlates each remaining PC's scores with next-season OBP [11.4],
4. inspects the loadings of the most target-correlated PCs,
5. cross-checks with each feature's direct Pearson/Spearman correlation [11.5].

The sample unit is a **batter-season**: features from season *s*, target = the same batter's OBP
in *s+1*. Only batters present in both seasons are used. This reads the batting CSVs directly
and does not build graphs or use the model.

## 11.2 `build_feature_target_table(seasons, path=GNN_DATA_DIR)`

| Arg | Meaning |
|---|---|
| `seasons` | iterable of feature seasons (str or int) |
| `path` | directory with `{season}_batting_data.csv` files |

**Returns:** `(X, y, meta)`
- `X`: DataFrame `[n, 89]`, batter features in CSV column order (no `ID`, no `OBP`), the same
  columns as the model's `batter.x` [04.5]
- `y`: Series `[n]`, next-season OBP
- `meta`: DataFrame with `ID`, `season`, `current_obp` (kept for reference only)

Raises `FileNotFoundError` if a season or season+1 batting file is missing.

## 11.3 `run_pca(X, min_variance=1e-4)`

Standardizes `X` (`StandardScaler`), fits `sklearn.decomposition.PCA` with all components, and
keeps those with explained-variance ratio ≥ `min_variance`.

**Why drop components:** many stats are exact or rounded functions of others (H = 1B+2B+3B+HR,
BB% ≈ BB/PA, ...). The feature matrix has rank 87 of 89, and about 24 components explain under
0.01% of the variance. Their scores are rounding noise and can correlate spuriously with the
target; before this filter, PC88, the H = 1B+2B+3B+HR identity, showed up with r = 0.31.

**Returns:** `(pca, scores, loadings, n_dropped)`
- `pca`: the fitted PCA (all components; `explained_variance_ratio_` covers all)
- `scores`: DataFrame `[n, k]`, columns `PC1..PCk`, retained components only
- `loadings`: DataFrame `[89 features, k]`, the component weights
- `n_dropped`: int

## 11.4 `pc_target_correlation(pca, scores, loadings, y)`

Pearson r between each retained PC and `y`. **Mutates `scores` and `loadings` in place**: each PC
is sign-flipped so that r ≥ 0, because PC signs are arbitrary. After that, a positive loading
means "higher values of this feature go with higher next-season OBP along this component".

**Returns:** DataFrame indexed by PC with `explained_variance`, `cumulative_variance`, `r_target`,
`p_value`, and `significant` (p < 0.05 / number of retained PCs, i.e. Bonferroni).

## 11.5 `feature_target_correlation(X, y, scores)`

**Returns:** DataFrame indexed by feature, sorted by |Pearson r| descending, with columns
`pearson_r`, `pearson_p`, `spearman_rho`, `main_pc`, `main_pc_share`.

`main_pc` is the retained PC that explains the largest share of that feature's variance (highest
squared correlation between feature and PC), and `main_pc_share` is that share. Don't use the raw
largest loading instead: redundant features get huge loadings on degenerate components.

## 11.6 `analyze(...)`

Runs 11.2–11.5 and writes everything to `out_dir` (created if missing; files are overwritten).

| Arg | Default | Meaning |
|---|---|---|
| `seasons` | | feature seasons to pool |
| `out_dir` | | output directory |
| `top_n` | 20 | features in the correlation chart and summary table |
| `n_pcs_plot` | 20 | PCs in the variance and PC-correlation charts |
| `top_pcs` | 3 | most target-correlated PCs whose loadings are plotted and summarized |
| `min_variance` | 1e-4 | passed to `run_pca` |

**Returns:** a results dict (also written to `summary.json`): `seasons`, `n_samples`, `n_features`,
`n_pcs_retained`, `n_pcs_dropped_degenerate`, `pcs_for_80pct_variance`, `pcs_for_90pct_variance`,
`significant_pcs`, `most_target_correlated_pcs` (`{pc: r}`), `top_features_by_abs_r`
(`{feature: r}`), and `current_season_obp_r` (a reference correlation for current OBP, which is not a
model input).

## 11.7 CLI and outputs

```
baseball-gnn feature-pca                              # train seasons from configs/default.toml
baseball-gnn feature-pca --seasons 2015 2016 2017 2018 2019 2021   # e.g. exclude 2020
baseball-gnn feature-pca --config configs/x.toml --top-n 30 --n-pcs 25 --out-dir analysis/x
```

Default output is `analysis/feature_pca/` (`ANALYSIS_DIR`, gitignored):

| File | Contents |
|---|---|
| `summary.md` | readable report: sample size, variance, significant PCs, top loadings per PC, feature table |
| `summary.json` | the results dict from 11.6 |
| `pc_summary.csv` | 11.4 output |
| `loadings.csv` | features × retained PCs (sign-oriented) |
| `feature_correlations.csv` | 11.5 output |
| `figures/explained_variance.png` | per-PC and cumulative variance [08.6] |
| `figures/pc_target_correlation.png` | r with the target per PC, significance highlighted [08.7] |
| `figures/pc_loadings.png` | top loadings of the `top_pcs` most target-correlated PCs [08.8] |
| `figures/feature_correlations.png` | top features by r, with a current-OBP reference line [08.7] |
| `figures/pc_scatter.png` | the two most target-correlated PCs, colored by target [08.4] |

## 11.8 Findings (train seasons 2015–2021, 585 batter-seasons)

- 15 PCs explain 80% of feature variance and 25 explain 90%. 65 PCs were retained and 24 dropped as degenerate.
- PCs significantly correlated with next-season OBP: **PC1 (r 0.31), PC2 (0.19), PC3 (0.41)**.
  - **PC3: plate discipline/contact.** +BB/K, +Contact%, +AVG; −SwStr%, −SO, −Swing%, −O-Swing%.
  - **PC1: playing time/volume.** wRC, R, H, Pitches, Balls, PA, AB.
  - **PC2: power vs. contact.** +HR/FB, ISO, TTO%, Hard%; −GB, 1B, Contact%.
- Strongest single features: WPA/LI 0.46, wRAA 0.46, Bat 0.45, BB/K 0.45, wOBA 0.44, wRC+ 0.44,
  BB% 0.43. Strongest negative: O-Swing% −0.34, Swing% −0.30, Soft% −0.28.
- **Current-season OBP (r 0.51) beats every feature the model uses.** It is excluded from `batter.x` [10.2].
- **2020 distorts volume stats.** 74 of the 77 batter-seasons with PC1 < −5 are from 2020 (mean
  PA 228 vs. 619). Excluding 2020, PC1 becomes the top component (r 0.43), current OBP rises to
  r 0.55, and BB/wRC climb into the top features. Counting stats are not comparable across seasons
  of different lengths.
- Earlier model permutation importance ranked SLv/FBv highest [10.3]. Those features are not
  among the top correlates here, which supports the view that the model is fitting noise.
