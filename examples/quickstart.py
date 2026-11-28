"""Quickstart: explain a multimodal clinical risk model.

Run:  python examples/quickstart.py
"""

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from clinexplain import (
    CounterfactualExplainer,
    make_multimodal_pipeline,
    make_synthetic_clinical,
)
from clinexplain.datasets import DISPLAY_NAMES, TABULAR_FEATURES

# 1. Synthetic multimodal data: lab values + a short clinical note per patient
df = make_synthetic_clinical(2000, random_state=0)
X, y = df.drop(columns="event"), df["event"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)

# 2. A model that fuses tabular values and note text
model = make_multimodal_pipeline(
    numeric=["age", "bmi", "systolic_bp", "hba1c", "ldl", "fasting_glucose", "egfr"],
    binary=["sex_male", "smoker"],
    text="note",
    estimator=LogisticRegression(max_iter=2000),
).fit(X_train, y_train)

# 3. Explain: age and sex never change; the note is held fixed
explainer = CounterfactualExplainer(
    model,
    X_train,
    features=TABULAR_FEATURES,
    immutable=["age", "sex_male"],
    class_names={0: "low risk", 1: "high risk"},
    display_names=DISPLAY_NAMES,
    max_changes=3,
)

patient = X_test[model.predict_proba(X_test)[:, 1] > 0.7].iloc[0]
result = explainer.explain(patient, n=3)

print(result.to_text())
print()
print(result.changes())
print()
print(explainer.sensitivity(patient, respect_constraints=True).sort_values(ascending=False))
