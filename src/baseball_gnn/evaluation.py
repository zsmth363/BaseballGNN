"""Reference models and significance tests used to judge a trained run.

Two non-graph reference models, both fit on the same labeled training batter-seasons the GNN
trains on (see pipeline.label_seasons):
  - linear: ordinary least squares of next-season OBP on current-season OBP (one variable),
  - ridge:  RidgeCV on every batter input feature the run uses (same feature options, standardized
            and clipped like the GNN inputs).

If the GNN beats linear but not ridge, the gain comes from the batter features, not the graph.

The significance test is a paired bootstrap over batters (and over seeds when several runs of the
same variant are pooled): it resamples which batters (and seeds) are in the test set and reports a
confidence interval for mean(model squared error - reference squared error). A negative upper bound
means the model is reliably better.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.preprocessing import StandardScaler

from baseball_gnn.data.hetero_dataset import batter_feature_frame
from baseball_gnn.paths import GNN_DATA_DIR

REFERENCES = ("linear", "ridge")
RIDGE_ALPHAS = np.logspace(-3, 4, 30)


def _batting_file(path, season):
    files = sorted(f for f in Path(path).iterdir() if str(season) in f.name and "batting" in f.name)
    if not files:
        raise FileNotFoundError(f"No batting file for season {season} in {path}")
    return files[0]


def reference_table(seasons, features=None, path=GNN_DATA_DIR):
    """
    Batter-seasons with features from season s and OBP from s+1 (batters present in both seasons).

    Args:
        seasons: feature seasons (str or int).
        features: FeatureConfig-like object passed to batter_feature_frame (same options as the run).
        path: directory of preprocessed batting CSVs.

    Returns:
        DataFrame with columns ID, season, current_obp, one column per batter feature
        (the names returned by batter_feature_frame, prefixed "f:"), and target.
        The prefixed feature column names are stored in `.attrs["feature_columns"]`.
    """
    frames, feature_cols = [], None
    for s in seasons:
        cur = pd.read_csv(_batting_file(path, s))
        nxt = pd.read_csv(_batting_file(path, int(s) + 1))[["ID", "OBP"]].rename(columns={"OBP": "target"})
        feats = batter_feature_frame(cur, features)
        feature_cols = list(feats.columns)
        df = pd.concat([cur[["ID"]], cur[["OBP"]].rename(columns={"OBP": "current_obp"}),
                        feats.add_prefix("f:")], axis=1)
        df = df.merge(nxt, on="ID", how="inner")
        df.insert(1, "season", str(s))
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out.attrs["feature_columns"] = ["f:" + c for c in feature_cols]
    return out


def fit_reference_models(train_seasons, features=None, clip_z=0.0, path=GNN_DATA_DIR):
    """
    Fit the linear and ridge references on the given labeled feature seasons.

    Returns:
        dict with "linear" (LinearRegression on current_obp), "ridge" (RidgeCV), "scaler"
        (StandardScaler for the ridge inputs), "clip_z", and "feature_columns".
    """
    tr = reference_table(train_seasons, features, path)
    cols = tr.attrs["feature_columns"]
    linear = LinearRegression().fit(tr[["current_obp"]], tr["target"])
    scaler = StandardScaler().fit(tr[cols].values)
    ridge = RidgeCV(alphas=RIDGE_ALPHAS).fit(_scale(scaler, tr[cols].values, clip_z), tr["target"])
    return {"linear": linear, "ridge": ridge, "scaler": scaler, "clip_z": clip_z, "feature_columns": cols}


def _scale(scaler, X, clip_z):
    Z = scaler.transform(X)
    return np.clip(Z, -clip_z, clip_z) if clip_z > 0 else Z


def reference_predictions(refs, season, features=None, path=GNN_DATA_DIR):
    """
    Reference-model predictions for one feature season.

    Returns:
        DataFrame with columns ID, target, linear, ridge (one row per batter present in season and season+1).
    """
    df = reference_table([season], features, path)
    X = _scale(refs["scaler"], df[refs["feature_columns"]].values, refs["clip_z"])
    return pd.DataFrame({
        "ID": df["ID"].values,
        "target": df["target"].values,
        "linear": refs["linear"].predict(df[["current_obp"]]),
        "ridge": refs["ridge"].predict(X),
    })


def ridge_node_base(refs, season, bmapping, features=None, path=GNN_DATA_DIR):
    """
    Ridge reference predictions for every batter with features in `season`, laid out as a graph
    node tensor (index = bmapping[ID]; 0 for batters absent that season). Used as the offset for
    residual models (model.residual_on = "ridge").
    """
    import torch

    cur = pd.read_csv(_batting_file(path, season))
    X = _scale(refs["scaler"], batter_feature_frame(cur, features).add_prefix("f:")[refs["feature_columns"]].values,
               refs["clip_z"])
    base = torch.zeros(len(bmapping), dtype=torch.float32)
    idx = torch.tensor([bmapping[i] for i in cur["ID"]], dtype=torch.long)
    base[idx] = torch.tensor(refs["ridge"].predict(X), dtype=torch.float32)
    return base


def paired_bootstrap(model_err, ref_err, n_boot=10000, ci=0.95, seed=0, strata=None):
    """
    Bootstrap CI for mean(model_err - ref_err), resampling batters and (if 2-D) seeds.

    Args:
        model_err: squared errors, shape [n_batters] for one run or [n_seeds, n_batters] for several
            seeds of the same variant evaluated on the same batters (same column order).
        ref_err: reference squared errors, shape [n_batters] (references are deterministic).
        n_boot: bootstrap replicates.
        ci: confidence level.
        seed: RNG seed (fixed so reports are repeatable).
        strata: optional label per batter (e.g. test season); batters are then resampled within each
            stratum, so every replicate keeps each stratum's size (rolling-origin pooling [12.9]).

    Returns:
        {"diff": observed mean difference, "ci_low": float, "ci_high": float,
         "p_better": share of replicates where the model is better (diff < 0)}
    """
    model_err = np.atleast_2d(np.asarray(model_err, dtype=float))
    ref_err = np.asarray(ref_err, dtype=float)
    n_seeds, n = model_err.shape
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(np.asarray(strata) == s) for s in np.unique(strata)] if strata is not None else None

    diffs = np.empty(n_boot)
    for b in range(n_boot):
        if groups is None:
            bi = rng.integers(0, n, n)
        else:
            bi = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups])
        si = rng.integers(0, n_seeds, n_seeds)
        diffs[b] = model_err[np.ix_(si, bi)].mean() - ref_err[bi].mean()

    alpha = (1 - ci) / 2
    return {
        "diff": float(model_err.mean() - ref_err.mean()),
        "ci_low": float(np.quantile(diffs, alpha)),
        "ci_high": float(np.quantile(diffs, 1 - alpha)),
        "p_better": float((diffs < 0).mean()),
    }
