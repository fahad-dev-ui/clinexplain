"""Evaluation metrics for explanations.

Counterfactual quality
    validity, proximity, sparsity, plausibility, diversity

Feature-attribution quality
    deletion faithfulness, stability
"""

from __future__ import annotations

from itertools import combinations
from typing import Callable, Dict, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def feature_scale(data: pd.DataFrame, features: Sequence[str]) -> Dict[str, float]:
    """Median absolute deviation per feature (std, then 1.0 as fallbacks)."""
    out = {}
    for f in features:
        col = data[f].to_numpy(float)
        mad = float(np.median(np.abs(col - np.median(col))))
        s = mad if mad > 1e-9 else float(np.std(col))
        out[f] = s if s > 1e-9 else 1.0
    return out


def validity(model, cfs: pd.DataFrame, target_idx: int, threshold: float = 0.5) -> float:
    """Share of counterfactuals that actually reach the target class."""
    if len(cfs) == 0:
        return 0.0
    p = np.asarray(model.predict_proba(cfs))[:, target_idx]
    return float(np.mean(p >= threshold))


def proximity(x: pd.Series, cfs: pd.DataFrame, features, scale) -> float:
    """Mean L1 distance from the patient, in MAD units (lower is better)."""
    if len(cfs) == 0:
        return float("nan")
    d = sum(np.abs(cfs[f].to_numpy(float) - float(x[f])) / scale[f] for f in features)
    return float(np.mean(d))


def sparsity(x: pd.Series, cfs: pd.DataFrame, features) -> float:
    """Mean number of features changed (lower is better)."""
    if len(cfs) == 0:
        return float("nan")
    changed = sum(
        (~np.isclose(cfs[f].to_numpy(float), float(x[f]))).astype(int) for f in features
    )
    return float(np.mean(changed))


def plausibility(
    cfs: pd.DataFrame, data: pd.DataFrame, features, scale, quantiles=(0.01, 0.99)
) -> Dict[str, float]:
    """Two plausibility checks (both on the features considered).

    ``in_range``: share of counterfactuals whose every value lies within the
    1st-99th percentile range of the data (higher is better).
    ``nn_distance``: mean distance to the nearest real record, in MAD units
    (lower means closer to real patients).
    """
    if len(cfs) == 0:
        return {"in_range": float("nan"), "nn_distance": float("nan")}
    lo = data[list(features)].quantile(quantiles[0])
    hi = data[list(features)].quantile(quantiles[1])
    vals = cfs[list(features)].astype(float)
    in_range = ((vals >= lo - 1e-9) & (vals <= hi + 1e-9)).all(axis=1).mean()
    s = np.array([scale[f] for f in features])
    D = data[list(features)].to_numpy(float) / s
    C = vals.to_numpy(float) / s
    nn = [np.min(np.abs(D - c).sum(axis=1)) for c in C]
    return {"in_range": float(in_range), "nn_distance": float(np.mean(nn))}


def diversity(cfs: pd.DataFrame, features, scale) -> float:
    """Mean pairwise distance between counterfactuals (higher is better)."""
    if len(cfs) < 2:
        return 0.0
    rows = cfs[list(features)].to_numpy(float) / np.array([scale[f] for f in features])
    return float(np.mean([np.abs(a - b).sum() for a, b in combinations(rows, 2)]))


def deletion_faithfulness(
    model,
    X: pd.DataFrame,
    attributions: pd.DataFrame,
    baseline,
    k: int = 3,
) -> float:
    """Mean drop in predicted-class probability when the top-``k`` features
    (by absolute attribution) are replaced with baseline values.

    ``baseline`` is either one Series of reference values, or a dict mapping
    each class index to a Series. With a dict, a patient predicted as class
    ``c`` gets the values in ``baseline[c]``; passing the typical values of
    the *other* class gives a contrastive test that avoids the problem of
    patients who already sit near a single global baseline.

    Higher means the attribution points at features the model truly uses.
    """
    drops = []
    P = np.asarray(model.predict_proba(X))
    for i in range(len(X)):
        cls = int(np.argmax(P[i]))
        top = attributions.iloc[i].abs().sort_values(ascending=False).index[:k]
        x = X.iloc[[i]].copy()
        base = baseline[cls] if isinstance(baseline, dict) else baseline
        for f in top:
            x[f] = base[f]
        drops.append(P[i, cls] - float(np.asarray(model.predict_proba(x))[0, cls]))
    return float(np.mean(drops))


def stability(
    explain_fn: Callable[[pd.DataFrame], pd.Series],
    X: pd.DataFrame,
    features,
    scale,
    noise: float = 0.05,
    random_state: int = 0,
) -> float:
    """Mean Spearman rank correlation between attributions of each patient
    and of a slightly perturbed copy (noise in MAD units). Higher is better.
    """
    rng = np.random.default_rng(random_state)
    cors = []
    for i in range(len(X)):
        x = X.iloc[[i]].copy()
        xn = x.copy()
        for f in features:
            xn[f] = float(x[f].iloc[0]) + rng.normal(0, noise * scale[f])
        a, b = explain_fn(x), explain_fn(xn)
        r = spearmanr(a.values, b.values).statistic
        cors.append(0.0 if np.isnan(r) else float(r))
    return float(np.mean(cors))
