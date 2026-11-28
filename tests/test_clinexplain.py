import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from clinexplain import (
    ConstraintSet,
    CounterfactualExplainer,
    FeatureConstraint,
    load_breast_cancer_diagnosis,
    make_multimodal_pipeline,
    make_synthetic_clinical,
)
from clinexplain import metrics
from clinexplain.datasets import TABULAR_FEATURES

NUMERIC = ["age", "bmi", "systolic_bp", "hba1c", "ldl", "fasting_glucose", "egfr"]
BINARY = ["sex_male", "smoker"]


@pytest.fixture(scope="module")
def setup():
    df = make_synthetic_clinical(800, random_state=1)
    X, y = df.drop(columns="event"), df["event"]
    model = make_multimodal_pipeline(
        NUMERIC, BINARY, text="note", estimator=LogisticRegression(max_iter=2000)
    ).fit(X, y)
    ex = CounterfactualExplainer(
        model, X, features=TABULAR_FEATURES, immutable=["age", "sex_male"],
        class_names={0: "low risk", 1: "high risk"},
    )
    high = X[model.predict_proba(X)[:, 1] > 0.7]
    return df, X, model, ex, high


def test_synthetic_data_shape():
    df = make_synthetic_clinical(500, random_state=0)
    assert len(df) == 500
    assert {"note", "event"} <= set(df.columns)
    assert 0.15 < df["event"].mean() < 0.45


def test_breast_cancer_loader():
    df = load_breast_cancer_diagnosis()
    assert "malignant" in df.columns
    assert set(df["malignant"].unique()) == {0, 1}


def test_counterfactuals_are_valid(setup):
    _, _, model, ex, high = setup
    res = ex.explain(high.iloc[0], n=3)
    assert res.found
    p = model.predict_proba(res.counterfactuals)[:, 0]
    assert np.all(p >= ex.threshold)


def test_immutable_and_text_unchanged(setup):
    _, _, _, ex, high = setup
    x = high.iloc[0]
    res = ex.explain(x, n=3)
    for _, cf in res.counterfactuals.iterrows():
        assert cf["age"] == x["age"]
        assert cf["sex_male"] == x["sex_male"]
        assert cf["note"] == x["note"]


def test_values_within_bounds(setup):
    _, _, _, ex, high = setup
    res = ex.explain(high.iloc[1], n=3)
    for f in TABULAR_FEATURES:
        c = ex.constraints[f]
        vals = res.counterfactuals[f].astype(float)
        assert (vals >= c.min_value - 1e-9).all() and (vals <= c.max_value + 1e-9).all()


def test_direction_constraint():
    df = make_synthetic_clinical(600, random_state=2)
    X, y = df.drop(columns="event"), df["event"]
    model = make_multimodal_pipeline(
        NUMERIC, BINARY, estimator=LogisticRegression(max_iter=2000)
    ).fit(X[NUMERIC + BINARY], y)
    cs = ConstraintSet.from_data(
        X, TABULAR_FEATURES, immutable=["age", "sex_male"],
        overrides={"egfr": {"direction": "increase"}},
    )
    ex = CounterfactualExplainer(model, X[NUMERIC + BINARY], TABULAR_FEATURES, constraints=cs)
    high = X[model.predict_proba(X[NUMERIC + BINARY])[:, 1] > 0.7][NUMERIC + BINARY]
    for i in range(min(5, len(high))):
        res = ex.explain(high.iloc[i], n=2)
        assert (res.counterfactuals["egfr"] >= high.iloc[i]["egfr"] - 1e-9).all()


def test_text_and_changes_table(setup):
    _, _, _, ex, high = setup
    res = ex.explain(high.iloc[0], n=2)
    text = res.to_text()
    assert "Model prediction: high risk" in text
    assert "low risk" in text
    ch = res.changes()
    assert {"feature", "original", "counterfactual_value"} <= set(ch.columns)
    assert not ch["feature"].isin(["age", "sex_male"]).any()


def test_sensitivity(setup):
    _, _, _, ex, high = setup
    s = ex.sensitivity(high.iloc[0], respect_constraints=True)
    assert s["age"] == 0.0 and s["sex_male"] == 0.0
    assert (s >= 0).all()


def test_invalid_constraint():
    with pytest.raises(ValueError):
        FeatureConstraint("x", direction="sideways")
    with pytest.raises(ValueError):
        FeatureConstraint("x", min_value=5, max_value=1)


def test_metrics_basic():
    data = pd.DataFrame({"a": [0.0, 1.0, 2.0, 3.0], "b": [1.0, 1.0, 2.0, 2.0]})
    sc = metrics.feature_scale(data, ["a", "b"])
    x = data.iloc[0]
    cfs = pd.DataFrame({"a": [1.0, 0.0], "b": [1.0, 2.0]})
    assert metrics.sparsity(x, cfs, ["a", "b"]) == 1.0
    assert metrics.proximity(x, cfs, ["a", "b"], sc) > 0
    assert metrics.diversity(cfs, ["a", "b"], sc) > 0
    pl = metrics.plausibility(cfs, data, ["a", "b"], sc)
    assert 0 <= pl["in_range"] <= 1
