# clinexplain

**Counterfactual explanations with clinical constraints for multimodal medical machine learning models.**

[![tests](https://github.com/fahad-dev-ui/clinexplain/actions/workflows/tests.yml/badge.svg)](https://github.com/fahad-dev-ui/clinexplain/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![PyPI](https://img.shields.io/pypi/v/clinexplain.svg)](https://pypi.org/project/clinexplain/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24633157.svg)](https://doi.org/10.5281/zenodo.24633157)

A risk score with no reason behind it is hard for a clinician to trust,
check or act on. `clinexplain` explains a diagnostic model's prediction the
way clinicians reason through a differential diagnosis, by showing **what
would have to be different about this patient for the prediction to change**:

```
Model prediction: high risk (probability 0.72).
Option 1: the prediction would change to low risk (probability 0.51) if HbA1c (%) were 5.30 (currently 7).
Option 2: the prediction would change to low risk (probability 0.51) if systolic BP (mmHg) were 131 (currently 157).
```

**Live demo:** [Hugging Face Space](https://huggingface.co/spaces/fahad-dev-ui/clinexplain) (synthetic patients)

## Features

- **Clinical constraints.** Immutable features (age, sex), plausible value
  ranges, an allowed direction of change, and a budget on how many features
  may change.
- **Multimodal models.** Works with any classifier that has `predict_proba`,
  including pipelines that fuse structured EHR data, clinical-note text and
  image embeddings. Notes and embeddings stay fixed while interpretable
  values are changed.
- **Sparse, close, diverse.** A greedy search followed by refinement keeps
  only the changes that are needed, as small as possible, and offers
  genuinely different alternatives.
- **Plain-language output** for clinicians, plus tables for analysis.
- **Counterfactual sensitivity:** a what-if feature-importance score.
- **Reproducible benchmark** against DiCE, SHAP and LIME.

## Install

```bash
pip install clinexplain            # once published on PyPI
# or, from source
pip install git+https://github.com/fahad-dev-ui/clinexplain.git
```

## Quickstart

```python
from sklearn.linear_model import LogisticRegression
from clinexplain import CounterfactualExplainer, make_multimodal_pipeline, make_synthetic_clinical
from clinexplain.datasets import DISPLAY_NAMES, TABULAR_FEATURES

df = make_synthetic_clinical(2000)                      # synthetic labs + clinical notes
X, y = df.drop(columns="event"), df["event"]

model = make_multimodal_pipeline(
    numeric=["age", "bmi", "systolic_bp", "hba1c", "ldl", "fasting_glucose", "egfr"],
    binary=["sex_male", "smoker"],
    text="note",
    estimator=LogisticRegression(max_iter=2000),
).fit(X, y)

explainer = CounterfactualExplainer(
    model, X,
    features=TABULAR_FEATURES,
    immutable=["age", "sex_male"],
    class_names={0: "low risk", 1: "high risk"},
    display_names=DISPLAY_NAMES,
    max_changes=3,
)

patient = X[model.predict_proba(X)[:, 1] > 0.7].iloc[0]   # a high-risk patient
result = explainer.explain(patient, n=3)
print(result.to_text())     # plain-language explanation
result.changes()            # table of proposed changes
explainer.sensitivity(patient)
```

### Custom clinical constraints

```python
from clinexplain import ConstraintSet

constraints = ConstraintSet.from_data(
    X, TABULAR_FEATURES, immutable=["age", "sex_male"],
    overrides={
        "hba1c": {"min_value": 5.0},                  # never suggest below 5.0%
        "systolic_bp": {"min_value": 110.0},
        "egfr": {"direction": "increase"},            # kidney function can only improve
    },
)
explainer = CounterfactualExplainer(model, X, TABULAR_FEATURES, constraints=constraints)
```

## How it works

1. Starting from the patient, try every allowed single-feature move on a grid
   of plausible values and keep the one that best trades off moving toward
   the target class against the size of the change.
2. Stop when the target-class probability passes the threshold.
3. Refine: undo changes that are not needed, then move each remaining change
   back as close to the original value as possible.
4. For several counterfactuals, penalise features already used so the
   alternatives differ.

## Benchmark

Run `pip install -e ".[benchmark]"` then `python benchmarks/run_benchmark.py`.
Gradient-boosting models, 30 test patients per dataset, 3 counterfactuals
each. Full tables are in [`benchmarks/results/RESULTS.md`](benchmarks/results/RESULTS.md).

**Counterfactuals** (proximity in MAD units, lower is better; in-range is the
share of counterfactuals with all values inside the 1st to 99th percentile):

| Dataset | Method | Validity | Proximity | Features changed | In range |
|---|---|---|---|---|---|
| Synthetic cohort | **clinexplain** | **1.00** | **3.88** | 2.34 | 0.97 |
| | DiCE (random) | 1.00 | 5.91 | **1.98** | 0.91 |
| | DiCE (genetic) | 0.97 | 7.98 | 5.73 | **1.00** |
| Breast cancer (WDBC) | **clinexplain** | **1.00** | **5.47** | 2.99 | **0.87** |
| | DiCE (random) | 1.00 | 12.81 | **2.51** | 0.78 |
| | DiCE (genetic) | 0.93 | 50.96 | 27.82 | 0.73 |

**Feature attributions** (faithfulness: drop in predicted-class probability
when the top 3 features are reset to the other class's median; stability:
Spearman correlation under small noise):

| Dataset | Method | Faithfulness | Stability |
|---|---|---|---|
| Synthetic cohort | **clinexplain sensitivity** | **0.31** | 0.97 |
| | SHAP | 0.25 | **0.99** |
| | LIME | 0.18 | 0.95 |
| | random (control) | 0.10 | n/a |
| Breast cancer (WDBC) | clinexplain sensitivity | 0.72 | **0.99** |
| | SHAP | **0.81** | 0.97 |
| | LIME | 0.77 | 0.58 |
| | random (control) | 0.10 | n/a |

In this benchmark, clinexplain produced the closest valid counterfactuals on
both datasets. DiCE (random) changed slightly fewer features, and SHAP was
more faithful on the breast-cancer data. These results come from two
datasets and one model type, so treat them as a starting point.

## Data

`make_synthetic_clinical` produces entirely **simulated** patients and is
safe for public demos. For research on real data, use credentialed sources
such as MIMIC-IV on PhysioNet and follow their data-use agreements. Never
publish credentialed records.

## Disclaimer

Research software. Not a medical device and not intended for clinical
decision-making.

## Citation

See [`CITATION.cff`](CITATION.cff), or use GitHub's "Cite this repository"
button.

## License

MIT
