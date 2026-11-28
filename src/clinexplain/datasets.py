"""Example datasets.

``make_synthetic_clinical`` generates a *synthetic* multimodal cohort
(structured EHR values plus a short clinical note per patient). It contains
no real patient data, so it is safe to use in public demos and tests.

``load_breast_cancer_diagnosis`` wraps scikit-learn's bundled Wisconsin
Diagnostic Breast Cancer data (features computed from digitised images of
fine-needle aspirates), which needs no download.

For research on real clinical data, use credentialed sources such as
MIMIC-IV from PhysioNet and follow their data-use agreements. Never publish
credentialed records in a public demo.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TABULAR_FEATURES = [
    "age",
    "sex_male",
    "bmi",
    "systolic_bp",
    "hba1c",
    "ldl",
    "fasting_glucose",
    "egfr",
    "smoker",
]

DISPLAY_NAMES = {
    "age": "age (years)",
    "sex_male": "male sex",
    "bmi": "BMI (kg/m2)",
    "systolic_bp": "systolic BP (mmHg)",
    "hba1c": "HbA1c (%)",
    "ldl": "LDL cholesterol (mg/dL)",
    "fasting_glucose": "fasting glucose (mg/dL)",
    "egfr": "eGFR (mL/min/1.73m2)",
    "smoker": "current smoker",
}

_SYMPTOMS = {
    "chest pain on exertion": 0.9,
    "shortness of breath": 0.6,
    "blurred vision": 0.4,
    "frequent urination": 0.4,
    "fatigue": 0.2,
    "no acute complaints": -0.5,
    "routine follow-up visit": -0.3,
    "exercises regularly": -0.6,
}


def make_synthetic_clinical(
    n: int = 2000, random_state: int = 0, prevalence: float = 0.3
) -> pd.DataFrame:
    """Synthetic cohort for a 5-year cardiometabolic-event risk task.

    Returns a DataFrame with tabular features, a ``note`` text column and a
    binary ``event`` outcome. Relationships are loosely based on known
    clinical risk factors but the data are entirely simulated.
    """
    rng = np.random.default_rng(random_state)
    age = np.clip(rng.normal(58, 12, n), 25, 90).round()
    sex = rng.integers(0, 2, n)
    bmi = np.clip(rng.normal(29, 5.5, n), 17, 55).round(1)
    sbp = np.clip(rng.normal(128 + 0.35 * (age - 58), 16, n), 90, 210).round()
    hba1c = np.clip(rng.normal(5.9 + 0.04 * (bmi - 29), 1.0, n), 4.2, 13).round(1)
    glucose = np.clip(28.7 * hba1c - 46.7 + rng.normal(0, 12, n), 60, 350).round()
    ldl = np.clip(rng.normal(120, 32, n), 40, 260).round()
    egfr = np.clip(rng.normal(90 - 0.6 * (age - 58), 15, n), 15, 130).round()
    smoker = (rng.random(n) < 0.18).astype(int)

    phrases = list(_SYMPTOMS)
    notes, note_effect = [], np.zeros(n)
    for i in range(n):
        k = rng.integers(1, 3)
        chosen = list(rng.choice(phrases, size=k, replace=False))
        notes.append("Patient seen in clinic; " + "; ".join(chosen) + ".")
        note_effect[i] = sum(_SYMPTOMS[c] for c in chosen)

    lin = (
        0.045 * (age - 58)
        + 0.35 * sex
        + 0.04 * (bmi - 29)
        + 0.025 * (sbp - 128)
        + 0.55 * (hba1c - 5.9)
        + 0.008 * (ldl - 120)
        - 0.012 * (egfr - 90)
        + 0.75 * smoker
        + note_effect
    )
    lo, hi = -10.0, 10.0
    for _ in range(60):  # calibrate intercept to target prevalence
        mid = (lo + hi) / 2
        if (1 / (1 + np.exp(-(lin + mid)))).mean() < prevalence:
            lo = mid
        else:
            hi = mid
    p = 1 / (1 + np.exp(-(lin + (lo + hi) / 2)))
    event = (rng.random(n) < p).astype(int)

    return pd.DataFrame(
        {
            "age": age,
            "sex_male": sex,
            "bmi": bmi,
            "systolic_bp": sbp,
            "hba1c": hba1c,
            "ldl": ldl,
            "fasting_glucose": glucose,
            "egfr": egfr,
            "smoker": smoker,
            "note": notes,
            "event": event,
        }
    )


def load_breast_cancer_diagnosis() -> pd.DataFrame:
    """Wisconsin Diagnostic Breast Cancer data with a ``malignant`` outcome."""
    from sklearn.datasets import load_breast_cancer

    ds = load_breast_cancer(as_frame=True)
    df = ds.frame.copy()
    df.columns = [c.replace(" ", "_") for c in df.columns]
    # sklearn codes 0 = malignant, 1 = benign; make 1 = malignant
    df["malignant"] = 1 - df.pop("target")
    return df
