"""Clinical constraints for counterfactual search.

A counterfactual is only useful to a clinician if the changes it proposes are
realistic: age and sex cannot change, lab values must stay in plausible
ranges, and some variables can only move in one direction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd

_DIRECTIONS = {"any", "increase", "decrease"}


@dataclass
class FeatureConstraint:
    """Rules for how a single feature may change.

    Parameters
    ----------
    name:
        Column name in the input data.
    mutable:
        If False the feature is never changed (e.g. age, sex).
    min_value, max_value:
        Plausible range. Defaults are inferred from the training data
        (1st and 99th percentiles) when built with :class:`ConstraintSet`.
    direction:
        ``"any"``, ``"increase"`` or ``"decrease"``.
    integer:
        Round proposed values to whole numbers.
    """

    name: str
    mutable: bool = True
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    direction: str = "any"
    integer: bool = False

    def __post_init__(self) -> None:
        if self.direction not in _DIRECTIONS:
            raise ValueError(
                f"direction for '{self.name}' must be one of {sorted(_DIRECTIONS)}"
            )
        if (
            self.min_value is not None
            and self.max_value is not None
            and self.min_value > self.max_value
        ):
            raise ValueError(f"min_value > max_value for '{self.name}'")

    def allows(self, original: float, proposed: float) -> bool:
        """Return True if moving from ``original`` to ``proposed`` is allowed."""
        if not self.mutable:
            return proposed == original
        if self.min_value is not None and proposed < self.min_value - 1e-12:
            return False
        if self.max_value is not None and proposed > self.max_value + 1e-12:
            return False
        if self.direction == "increase" and proposed < original:
            return False
        if self.direction == "decrease" and proposed > original:
            return False
        return True


@dataclass
class ConstraintSet:
    """A collection of :class:`FeatureConstraint` objects keyed by feature."""

    constraints: Dict[str, FeatureConstraint] = field(default_factory=dict)

    @classmethod
    def from_data(
        cls,
        data: pd.DataFrame,
        features: Iterable[str],
        immutable: Iterable[str] = (),
        overrides: Optional[Dict[str, dict]] = None,
        quantiles: tuple = (0.01, 0.99),
    ) -> "ConstraintSet":
        """Infer plausible ranges from data, then apply overrides.

        Example
        -------
        >>> cs = ConstraintSet.from_data(
        ...     df, features=["age", "hba1c"], immutable=["age"],
        ...     overrides={"hba1c": {"min_value": 4.0}})
        """
        immutable = set(immutable)
        overrides = overrides or {}
        out: Dict[str, FeatureConstraint] = {}
        for f in features:
            col = pd.to_numeric(data[f], errors="coerce").dropna()
            if col.nunique() <= 2:  # binary: keep both values
                lo, hi = float(col.min()), float(col.max())
            else:
                lo, hi = (float(v) for v in np.quantile(col, quantiles))
            is_int = bool(np.all(np.isclose(col, np.round(col))))
            kwargs = dict(
                name=f,
                mutable=f not in immutable,
                min_value=lo,
                max_value=hi,
                integer=is_int,
            )
            kwargs.update(overrides.get(f, {}))
            out[f] = FeatureConstraint(**kwargs)
        return cls(out)

    def __getitem__(self, name: str) -> FeatureConstraint:
        return self.constraints[name]

    def __contains__(self, name: str) -> bool:
        return name in self.constraints

    @property
    def mutable_features(self) -> list:
        return [f for f, c in self.constraints.items() if c.mutable]
