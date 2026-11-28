"""Model-agnostic counterfactual explanations with clinical constraints.

The explainer answers the question a clinician actually asks of a model:
*"What would have to be different about this patient for the prediction to
change?"*

It works with any classifier exposing ``predict_proba`` on a pandas
DataFrame, including scikit-learn pipelines that fuse several data
modalities (tabular EHR values, clinical-note text, image embeddings).
Only the interpretable features you list are changed; every other column
(for example free-text notes or image embeddings) is held fixed and still
conditions the prediction.

Algorithm (greedy sparse search with refinement):

1. Start from the patient. At each step, try every allowed single-feature
   move on a grid of plausible values and keep the move that best trades
   off "closer to the target class" against "smaller change".
2. Stop as soon as the target-class probability passes the threshold.
3. Refine: undo any change that is not needed, then move each remaining
   change back as close to the original value as possible.
4. For several counterfactuals, penalise features already used so that the
   alternatives are genuinely different.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional

import numpy as np
import pandas as pd

from .constraints import ConstraintSet

_EPS = 1e-9


def _fmt(v) -> str:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if np.isclose(f, round(f)):
        return str(int(round(f)))
    return f"{f:.2f}"


@dataclass
class CounterfactualResult:
    """Counterfactuals for one patient, with readable summaries."""

    original: pd.DataFrame
    counterfactuals: pd.DataFrame
    original_proba: float
    current_proba: float
    counterfactual_probas: List[float]
    target_class: object
    target_label: str
    current_label: str
    features: List[str]
    threshold: float
    display_names: Dict[str, str] = field(default_factory=dict)
    binary_features: List[str] = field(default_factory=list)

    def _value(self, f, v) -> str:
        if f in self.binary_features:
            return "yes" if float(v) >= 0.5 else "no"
        return _fmt(v)

    def __len__(self) -> int:
        return len(self.counterfactuals)

    @property
    def found(self) -> bool:
        return len(self.counterfactuals) > 0

    def changes(self) -> pd.DataFrame:
        """Long table: one row per changed feature per counterfactual."""
        rows = []
        orig = self.original.iloc[0]
        for i, (_, cf) in enumerate(self.counterfactuals.iterrows()):
            for f in self.features:
                if not np.isclose(float(cf[f]), float(orig[f])):
                    rows.append(
                        {
                            "counterfactual": i + 1,
                            "feature": f,
                            "original": orig[f],
                            "counterfactual_value": cf[f],
                            "change": float(cf[f]) - float(orig[f]),
                            f"p({self.target_label})": self.counterfactual_probas[i],
                        }
                    )
        return pd.DataFrame(rows)

    def to_text(self) -> str:
        """Plain-language explanation for clinicians."""
        name = lambda f: self.display_names.get(f, f)  # noqa: E731
        p0 = self.current_proba
        lines = [
            f"Model prediction: {self.current_label} "
            f"(probability {p0:.2f})."
        ]
        if not self.found:
            lines.append(
                "No counterfactual found within the allowed clinical "
                "constraints. The prediction is robust to plausible changes "
                "in the features considered."
            )
            return "\n".join(lines)
        orig = self.original.iloc[0]
        for i, (_, cf) in enumerate(self.counterfactuals.iterrows()):
            parts = [
                f"{name(f)} were {self._value(f, cf[f])} "
                f"(currently {self._value(f, orig[f])})"
                for f in self.features
                if not np.isclose(float(cf[f]), float(orig[f]))
            ]
            lines.append(
                f"Option {i + 1}: the prediction would change to "
                f"{self.target_label} (probability "
                f"{self.counterfactual_probas[i]:.2f}) if "
                + " and ".join(parts)
                + "."
            )
        return "\n".join(lines)

    def __repr__(self) -> str:  # pragma: no cover - convenience
        return self.to_text()


class CounterfactualExplainer:
    """Find small, clinically plausible changes that flip a prediction.

    Parameters
    ----------
    model:
        Fitted classifier with ``predict_proba(DataFrame)``.
    data:
        Reference (training) data. Used to infer plausible ranges, value
        grids and the scale of each feature.
    features:
        Numeric or binary columns the explainer may consider. Columns not
        listed (e.g. note text, image embeddings) are always held fixed.
    immutable:
        Features that are reported but never changed (e.g. age, sex).
    constraints:
        Optional :class:`ConstraintSet`; inferred from ``data`` if omitted.
    threshold:
        Target-class probability a counterfactual must reach.
    n_grid:
        Number of candidate values per feature (quantiles of the data).
    distance_weight:
        Trade-off between moving toward the target and staying close.
    diversity_weight:
        Penalty for reusing features across multiple counterfactuals.
    max_changes:
        Maximum number of features changed in one counterfactual.
    class_names:
        Optional mapping from class value to a readable label.
    display_names:
        Optional mapping from column name to a readable name.
    """

    def __init__(
        self,
        model,
        data: pd.DataFrame,
        features: Iterable[str],
        immutable: Iterable[str] = (),
        constraints: Optional[ConstraintSet] = None,
        threshold: float = 0.5,
        n_grid: int = 25,
        distance_weight: float = 0.05,
        diversity_weight: float = 0.3,
        max_changes: Optional[int] = None,
        class_names: Optional[Mapping] = None,
        display_names: Optional[Mapping[str, str]] = None,
    ) -> None:
        self.model = model
        self.data = data.reset_index(drop=True)
        self.features = list(features)
        missing = [f for f in self.features if f not in self.data.columns]
        if missing:
            raise KeyError(f"features not found in data: {missing}")
        if constraints is None:
            constraints = ConstraintSet.from_data(self.data, self.features, immutable)
        else:
            inferred = ConstraintSet.from_data(self.data, self.features, immutable)
            for f in self.features:
                if f not in constraints:
                    constraints.constraints[f] = inferred[f]
        self.constraints = constraints
        if not 0.0 < threshold < 1.0:
            raise ValueError("threshold must be between 0 and 1")
        self.threshold = threshold
        self.distance_weight = distance_weight
        self.diversity_weight = diversity_weight
        self.max_changes = max_changes
        self.class_names = dict(class_names or {})
        self.display_names = dict(display_names or {})
        self.classes_ = list(getattr(model, "classes_", [0, 1]))

        self.scale: Dict[str, float] = {}
        self.grid: Dict[str, np.ndarray] = {}
        for f in self.features:
            col = pd.to_numeric(self.data[f], errors="coerce").dropna().to_numpy(float)
            mad = float(np.median(np.abs(col - np.median(col))))
            scale = mad if mad > _EPS else float(np.std(col))
            self.scale[f] = scale if scale > _EPS else 1.0
            uniq = np.unique(col)
            if len(uniq) <= n_grid:
                g = uniq
            else:
                g = np.unique(np.quantile(col, np.linspace(0, 1, n_grid)))
            c = self.constraints[f]
            if c.min_value is not None:
                g = g[g >= c.min_value - _EPS]
            if c.max_value is not None:
                g = g[g <= c.max_value + _EPS]
            if c.integer:
                g = np.unique(np.round(g))
            self.grid[f] = g

    # ------------------------------------------------------------------ utils
    def _label(self, cls) -> str:
        return str(self.class_names.get(cls, f"class {cls}"))

    def _proba(self, df: pd.DataFrame, idx: int) -> np.ndarray:
        return np.asarray(self.model.predict_proba(df))[:, idx]

    def _distance(self, x: pd.Series, df: pd.DataFrame) -> np.ndarray:
        d = np.zeros(len(df))
        for f in self.features:
            d += np.abs(df[f].to_numpy(float) - float(x[f])) / self.scale[f]
        return d

    @staticmethod
    def _as_row(x) -> pd.DataFrame:
        if isinstance(x, pd.Series):
            return x.to_frame().T.infer_objects()
        if isinstance(x, pd.DataFrame):
            if len(x) != 1:
                raise ValueError("explain() takes a single patient (one row)")
            return x.copy()
        raise TypeError("x must be a pandas Series or a one-row DataFrame")

    def _candidates(self, current: pd.DataFrame, x0: pd.Series, skip: set):
        meta = []
        cur = current.iloc[0]
        for f in self.features:
            c = self.constraints[f]
            if not c.mutable or f in skip:
                continue
            for v in self.grid[f]:
                if np.isclose(v, float(cur[f])):
                    continue
                if c.allows(float(x0[f]), float(v)):
                    meta.append((f, float(v)))
        if not meta:
            return None, meta
        batch = current.loc[current.index.repeat(len(meta))].reset_index(drop=True)
        for f in {m[0] for m in meta}:
            batch[f] = batch[f].astype(float)
        for i, (f, v) in enumerate(meta):
            batch.at[i, f] = v
        return batch, meta

    # ---------------------------------------------------------------- search
    def _search(self, x: pd.DataFrame, tidx: int, used: Dict[str, int]):
        x0 = x.iloc[0]
        current = x.copy()
        for f in self.features:
            current[f] = current[f].astype(float)
        changed: set = set()
        n_mut = len(self.constraints.mutable_features)
        max_feats = min(self.max_changes or n_mut, n_mut)
        for _ in range(2 * n_mut):
            p_cur = float(self._proba(current, tidx)[0])
            if p_cur >= self.threshold:
                return current, changed
            # once the change budget is used, only refine features already changed
            skip = (
                set(self.constraints.mutable_features) - changed
                if len(changed) >= max_feats
                else set()
            )
            batch, meta = self._candidates(current, x0, skip)
            if batch is None:
                return None, changed
            p = self._proba(batch, tidx)
            improving = p > p_cur + 1e-6
            if not improving.any():
                return None, changed
            hinge = np.maximum(0.0, self.threshold + 0.02 - p)
            dist = self._distance(x0, batch)
            pen = np.array([used.get(f, 0) for f, _ in meta], dtype=float)
            score = hinge + self.distance_weight * dist + self.diversity_weight * pen
            score[~improving] = np.inf
            best = int(np.argmin(score))
            f, v = meta[best]
            current.iloc[0, current.columns.get_loc(f)] = v
            changed.add(f)
        if float(self._proba(current, tidx)[0]) >= self.threshold:
            return current, changed
        return None, changed

    def _refine(self, x: pd.DataFrame, cf: pd.DataFrame, changed: set, tidx: int):
        x0 = x.iloc[0]
        cf = cf.copy()
        # 1) drop changes that are not needed (largest normalised change first)
        order = sorted(
            changed,
            key=lambda f: -abs(float(cf.iloc[0][f]) - float(x0[f])) / self.scale[f],
        )
        for f in order:
            trial = cf.copy()
            trial.iloc[0, trial.columns.get_loc(f)] = float(x0[f])
            if self._proba(trial, tidx)[0] >= self.threshold:
                cf = trial
                changed = changed - {f}
        # 2) move each remaining change as close to the original as possible
        for f in sorted(changed):
            o, v = float(x0[f]), float(cf.iloc[0][f])
            lo, hi = min(o, v), max(o, v)
            vals = [g for g in self.grid[f] if lo - _EPS <= g <= hi + _EPS and not np.isclose(g, o)]
            vals = sorted(vals, key=lambda g: abs(g - o))
            if not vals:
                continue
            batch = cf.loc[cf.index.repeat(len(vals))].reset_index(drop=True)
            batch[f] = np.asarray(vals, float)
            ok = np.where(self._proba(batch, tidx) >= self.threshold)[0]
            if len(ok):
                cf.iloc[0, cf.columns.get_loc(f)] = vals[int(ok[0])]
        return cf, changed

    # ------------------------------------------------------------------- API
    def explain(self, x, n: int = 3, target_class=None) -> CounterfactualResult:
        """Return up to ``n`` diverse counterfactuals for one patient.

        Parameters
        ----------
        x:
            One patient: a pandas Series or a one-row DataFrame with the same
            columns as the training data.
        n:
            Number of alternative counterfactuals to look for.
        target_class:
            Desired class. Defaults to the opposite of the current prediction
            (binary models).
        """
        x = self._as_row(x).reset_index(drop=True)
        probs = np.asarray(self.model.predict_proba(x))[0]
        cur_idx = int(np.argmax(probs))
        if target_class is None:
            if len(self.classes_) != 2:
                raise ValueError("target_class is required for multi-class models")
            tidx = 1 - cur_idx
        else:
            tidx = self.classes_.index(target_class)
        tcls = self.classes_[tidx]

        used: Dict[str, int] = {}
        found: List[pd.DataFrame] = []
        seen = set()
        for _ in range(max(1, n) * 2):
            if len(found) >= n:
                break
            cf, changed = self._search(x, tidx, used)
            if cf is None:
                # make the next attempt avoid the features that failed
                for f in changed or self.constraints.mutable_features:
                    used[f] = used.get(f, 0) + 1
                if not changed:
                    break
                continue
            cf, changed = self._refine(x, cf, changed, tidx)
            key = tuple(round(float(cf.iloc[0][f]), 6) for f in self.features)
            for f in changed:
                used[f] = used.get(f, 0) + 1
            if key in seen:
                continue
            seen.add(key)
            found.append(cf)

        cfs = pd.concat(found, ignore_index=True) if found else x.iloc[0:0].copy()
        cf_p = [float(p) for p in self._proba(cfs, tidx)] if found else []
        return CounterfactualResult(
            original=x,
            counterfactuals=cfs,
            original_proba=float(probs[tidx]),
            current_proba=float(probs[cur_idx]),
            counterfactual_probas=cf_p,
            target_class=tcls,
            target_label=self._label(tcls),
            current_label=self._label(self.classes_[cur_idx]),
            features=self.features,
            threshold=self.threshold,
            display_names=self.display_names,
            binary_features=[
                f for f in self.features
                if set(np.unique(self.data[f].dropna().astype(float))) <= {0.0, 1.0}
            ],
        )

    def sensitivity(self, x, respect_constraints: bool = False) -> pd.Series:
        """Counterfactual sensitivity: a feature-importance score.

        For each feature, the largest drop in the probability of the
        currently predicted class achievable by changing *only that
        feature* to a plausible value. Unlike additive attributions, the
        score has a direct "what-if" meaning.
        """
        x = self._as_row(x).reset_index(drop=True)
        x0 = x.iloc[0]
        probs = np.asarray(self.model.predict_proba(x))[0]
        cidx = int(np.argmax(probs))
        out = {}
        for f in self.features:
            c = self.constraints[f]
            vals = [
                float(v)
                for v in self.grid[f]
                if not np.isclose(v, float(x0[f]))
                and (not respect_constraints or c.allows(float(x0[f]), float(v)))
            ]
            if not vals:
                out[f] = 0.0
                continue
            batch = x.loc[x.index.repeat(len(vals))].reset_index(drop=True)
            batch[f] = np.asarray(vals, float)
            out[f] = float(max(0.0, probs[cidx] - self._proba(batch, cidx).min()))
        return pd.Series(out, name="sensitivity")
