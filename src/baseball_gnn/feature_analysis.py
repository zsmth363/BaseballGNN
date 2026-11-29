"""Feature analysis: which batter input features relate to next-season OBP.

PCA is unsupervised, so it can't rank features against the target on its own. The analysis:
  1. standardize the 89 batter features and fit PCA on them,
  2. correlate each principal component's scores with next-season OBP,
  3. read off the features that load most heavily on the target-correlated components,
  4. cross-check with each feature's direct correlation with the target.

Each sample is one batter-season: features from season s, target = that batter's OBP in s+1.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from baseball_gnn.paths import GNN_DATA_DIR
from baseball_gnn.visualization import (plot_explained_variance, plot_pc_loadings, plot_pca,
                                        plot_signed_bars)


def _batting_file(path, season):
    files = sorted(f for f in Path(path).iterdir() if str(season) in f.name and "batting" in f.name)
    if not files:
        raise FileNotFoundError(f"No batting file for season {season} in {path}")
    return files[0]


def build_feature_target_table(seasons, path=GNN_DATA_DIR):
    """
    Pair each batter's season-s features with their season-s+1 OBP.

    Args:
        seasons: iterable of feature seasons (str or int).
        path: directory of preprocessed batting CSVs.

    Returns:
        X (DataFrame [n, 89]): batter features in CSV column order (no ID, no OBP).
        y (Series [n]): next-season OBP.
        meta (DataFrame [n]): ID, season, and current-season OBP (kept for reference only).
    """
    rows = []
    for s in seasons:
        cur = pd.read_csv(_batting_file(path, s))
        nxt = pd.read_csv(_batting_file(path, int(s) + 1))[["ID", "OBP"]].rename(columns={"OBP": "target"})
        merged = cur.merge(nxt, on="ID", how="inner")
        merged["season"] = str(s)
        rows.append(merged)
    df = pd.concat(rows, ignore_index=True)
    meta = df[["ID", "season", "OBP"]].rename(columns={"OBP": "current_obp"})
    y = df["target"]
    X = df.drop(columns=["ID", "season", "OBP", "target"])
    return X, y, meta


def run_pca(X, min_variance=1e-4):
    """
    Standardize X, fit PCA, and keep components explaining at least `min_variance` of the variance.

    Many batter stats are exact or rounded functions of others (H = 1B+2B+3B+HR, BB% ~ BB/PA, ...).
    Those identities produce near-zero-variance components whose scores are rounding noise, and
    which can correlate spuriously with the target, so they are dropped.

    Returns:
        pca (fitted sklearn PCA, all components),
        scores (DataFrame [n, k], columns PC1..PCk, retained components only),
        loadings (DataFrame [features, k]): component weights per feature,
        n_dropped (int): components discarded as numerically degenerate.
    """
    Z = StandardScaler().fit_transform(X.values)
    pca = PCA().fit(Z)
    keep = int((pca.explained_variance_ratio_ >= min_variance).sum())
    cols = [f"PC{i + 1}" for i in range(keep)]
    scores = pd.DataFrame(pca.transform(Z)[:, :keep], columns=cols, index=X.index)
    loadings = pd.DataFrame(pca.components_[:keep].T, index=X.columns, columns=cols)
    return pca, scores, loadings, pca.n_components_ - keep


def pc_target_correlation(pca, scores, loadings, y):
    """
    Pearson r between each PC's scores and the target.

    PC signs are arbitrary, so each PC (scores and loadings) is flipped in place so that its
    correlation with the target is >= 0. A positive loading then means "higher values of this
    feature go with higher next-season OBP along this component".

    Returns:
        DataFrame indexed by PC: explained_variance, cumulative_variance, r_target, p_value,
        significant (p < 0.05 after Bonferroni correction across the retained PCs).
    """
    out = []
    n_pcs = scores.shape[1]
    for i, pc in enumerate(scores.columns):
        r, p = stats.pearsonr(scores[pc], y)
        if r < 0:
            scores[pc] *= -1
            loadings[pc] *= -1
            r = -r
        out.append({"pc": pc, "explained_variance": pca.explained_variance_ratio_[i],
                    "r_target": r, "p_value": p})
    df = pd.DataFrame(out).set_index("pc")
    df["cumulative_variance"] = df["explained_variance"].cumsum()
    df["significant"] = df["p_value"] < 0.05 / n_pcs
    return df[["explained_variance", "cumulative_variance", "r_target", "p_value", "significant"]]


def feature_target_correlation(X, y, scores):
    """
    Direct per-feature association with the target.

    Returns:
        DataFrame indexed by feature, sorted by |pearson_r| descending: pearson_r, pearson_p,
        spearman_rho, main_pc (the retained PC that explains the largest share of this feature's
        variance) and main_pc_share (that share, i.e. squared correlation of feature and PC).
    """
    Zx = (X - X.mean()) / X.std()
    Zs = (scores - scores.mean()) / scores.std()
    shares = (Zx.T @ Zs / (len(X) - 1)) ** 2          # [features, PCs] squared correlations
    rows = []
    for col in X.columns:
        r, p = stats.pearsonr(X[col], y)
        rho, _ = stats.spearmanr(X[col], y)
        rows.append({"feature": col, "pearson_r": r, "pearson_p": p, "spearman_rho": rho,
                     "main_pc": shares.loc[col].idxmax(), "main_pc_share": shares.loc[col].max()})
    df = pd.DataFrame(rows).set_index("feature")
    return df.reindex(df["pearson_r"].abs().sort_values(ascending=False).index)


def _n_pcs_for(cum, threshold):
    return int(np.searchsorted(cum.values, threshold) + 1)


def analyze(seasons, out_dir, top_n=20, n_pcs_plot=20, top_pcs=3, min_variance=1e-4, path=GNN_DATA_DIR):
    """
    Run the full analysis and write CSVs, figures, and a markdown summary to out_dir.

    Args:
        seasons: feature seasons to pool (targets come from each season + 1).
        out_dir: output directory (created if missing; files are overwritten).
        top_n: features shown in the correlation chart and summary.
        n_pcs_plot: PCs shown in the variance and PC-correlation charts.
        top_pcs: number of most target-correlated PCs whose loadings are plotted and summarized.
        min_variance: drop PCs explaining less than this share of variance (see run_pca).

    Returns:
        dict of headline results (also written to summary.json).
    """
    out_dir = Path(out_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    X, y, meta = build_feature_target_table(seasons, path)
    pca, scores, loadings, n_dropped = run_pca(X, min_variance)
    pc_summary = pc_target_correlation(pca, scores, loadings, y)
    feat_corr = feature_target_correlation(X, y, scores)
    best_pcs = pc_summary["r_target"].sort_values(ascending=False).index[:top_pcs].tolist()
    current_obp_r = float(stats.pearsonr(meta["current_obp"], y)[0])

    # ---- tables
    pc_summary.to_csv(out_dir / "pc_summary.csv")
    loadings.to_csv(out_dir / "loadings.csv")
    feat_corr.to_csv(out_dir / "feature_correlations.csv")

    # ---- figures
    shown = pc_summary.iloc[:n_pcs_plot]
    plot_explained_variance(shown["explained_variance"].values, shown["cumulative_variance"].values,
                            path=fig_dir / "explained_variance.png")
    plot_signed_bars(shown["r_target"].values, shown.index.tolist(), sort=False,
                     title="Correlation of each principal component with next-season OBP",
                     xlabel="Pearson r (PC sign oriented so r ≥ 0)",
                     highlight=shown["significant"].values, highlight_label="significant (Bonferroni)",
                     path=fig_dir / "pc_target_correlation.png")
    plot_pc_loadings(loadings, best_pcs, pc_summary.loc[best_pcs, "r_target"].values, top_n=10,
                     path=fig_dir / "pc_loadings.png")
    top = feat_corr.iloc[:top_n]
    plot_signed_bars(top["pearson_r"].values, top.index.tolist(), sort=True,
                     title=f"Top {len(top)} batter features by correlation with next-season OBP",
                     xlabel="Pearson r with next-season OBP",
                     reference=(current_obp_r, f"current-season OBP (not a model input): r = {current_obp_r:.2f}"),
                     path=fig_dir / "feature_correlations.png")
    plot_pca(scores[best_pcs[:2]].values, y.values,
             title=f"{best_pcs[0]} vs {best_pcs[1]} (the two PCs most correlated with OBP)",
             xlabel=best_pcs[0], ylabel=best_pcs[1], path=fig_dir / "pc_scatter.png")
    plt.close("all")

    # ---- summary
    cum = pc_summary["cumulative_variance"]
    results = {
        "seasons": [str(s) for s in seasons],
        "n_samples": int(len(y)),
        "n_features": int(X.shape[1]),
        "n_pcs_retained": int(scores.shape[1]),
        "n_pcs_dropped_degenerate": int(n_dropped),
        "pcs_for_80pct_variance": _n_pcs_for(cum, 0.80),
        "pcs_for_90pct_variance": _n_pcs_for(cum, 0.90),
        "significant_pcs": pc_summary.index[pc_summary["significant"]].tolist(),
        "most_target_correlated_pcs": {pc: round(float(pc_summary.loc[pc, "r_target"]), 3) for pc in best_pcs},
        "top_features_by_abs_r": {f: round(float(r), 3) for f, r in feat_corr["pearson_r"].iloc[:top_n].items()},
        "current_season_obp_r": round(current_obp_r, 3),
    }
    (out_dir / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (out_dir / "summary.md").write_text(
        _summary_markdown(results, pc_summary, loadings, best_pcs, feat_corr, top_n), encoding="utf-8")
    return results


def _summary_markdown(res, pc_summary, loadings, best_pcs, feat_corr, top_n):
    L = [
        "# Batter feature PCA vs next-season OBP", "",
        f"- Feature seasons: {', '.join(res['seasons'])} (target = OBP in the following season)",
        f"- Samples (batter-seasons): {res['n_samples']}; features: {res['n_features']}",
        f"- PCs retained: {res['n_pcs_retained']}; dropped as degenerate (< 0.01% variance, from exact or "
        f"rounded identities between stats such as H = 1B+2B+3B+HR): {res['n_pcs_dropped_degenerate']}",
        f"- PCs needed for 80% / 90% of variance: {res['pcs_for_80pct_variance']} / {res['pcs_for_90pct_variance']}",
        f"- PCs significantly correlated with the target (Bonferroni p < 0.05): "
        f"{', '.join(res['significant_pcs']) or 'none'}",
        f"- Reference: current-season OBP (excluded from model inputs) has r = {res['current_season_obp_r']:.3f}",
        "", "## Most target-correlated components", "",
    ]
    for pc in best_pcs:
        row = pc_summary.loc[pc]
        L.append(f"### {pc}: r = {row.r_target:.3f}, explains {row.explained_variance:.1%} of feature variance")
        top = loadings[pc].reindex(loadings[pc].abs().sort_values(ascending=False).index)[:10]
        L += ["", "| feature | loading |", "|---|---|"]
        L += [f"| {f} | {v:+.3f} |" for f, v in top.items()]
        L.append("")
    L += ["## Features by direct correlation with next-season OBP", "",
          "| feature | Pearson r | Spearman ρ | main PC (share of feature variance) |", "|---|---|---|---|"]
    for f, row in feat_corr.iloc[:top_n].iterrows():
        L.append(f"| {f} | {row.pearson_r:+.3f} | {row.spearman_rho:+.3f} | {row.main_pc} ({row.main_pc_share:.0%}) |")
    return "\n".join(L) + "\n"
