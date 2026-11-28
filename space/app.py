"""Hugging Face Space demo for clinexplain.

Pick a synthetic patient (or edit the values), and see the model's
prediction plus "what would change the prediction" counterfactuals.

All data here is SYNTHETIC. This is a research demo, not a medical device.
"""

import gradio as gr
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from clinexplain import (
    ConstraintSet,
    CounterfactualExplainer,
    make_multimodal_pipeline,
    make_synthetic_clinical,
)
from clinexplain.datasets import DISPLAY_NAMES

# Fasting glucose is left out of the demo model: it is nearly collinear with
# HbA1c, which makes a linear model's coefficients hard to interpret.
NUMERIC = ["age", "bmi", "systolic_bp", "hba1c", "ldl", "egfr"]
FEATURES = NUMERIC[:1] + ["sex_male"] + NUMERIC[1:] + ["smoker"]
BINARY = ["sex_male", "smoker"]
CLASS_NAMES = {0: "low risk", 1: "high risk"}

# ---------------------------------------------------------------- model
df = make_synthetic_clinical(3000, random_state=0)
X, y = df[FEATURES + ["note"]], df["event"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=0, stratify=y
)
# Logistic regression keeps risk monotonic in each lab value, which gives
# clinically coherent counterfactuals. Swap in any classifier you like.
model = make_multimodal_pipeline(
    NUMERIC, BINARY, text="note", estimator=LogisticRegression(max_iter=2000)
).fit(X_train, y_train)
# Clinically plausible targets: never suggest values outside these ranges.
constraints = ConstraintSet.from_data(
    X_train,
    FEATURES,
    immutable=["age", "sex_male"],
    overrides={
        "bmi": {"min_value": 20.0, "max_value": 45.0},
        "systolic_bp": {"min_value": 110.0, "max_value": 180.0},
        "hba1c": {"min_value": 5.0, "max_value": 10.0},
        "ldl": {"min_value": 60.0, "max_value": 200.0},
        "egfr": {"min_value": 30.0, "max_value": 110.0},
    },
)
explainer = CounterfactualExplainer(
    model,
    X_train,
    features=FEATURES,
    constraints=constraints,
    class_names=CLASS_NAMES,
    display_names=DISPLAY_NAMES,
    max_changes=3,
)

proba = model.predict_proba(X_test)[:, 1]
sample = pd.concat(
    [X_test[proba > 0.6].head(8), X_test[proba < 0.3].head(4)]
).reset_index(drop=True)


def _label(i, row):
    sex = "M" if row["sex_male"] == 1 else "F"
    return f"Patient {i + 1}: {int(row['age'])} y, {sex}, HbA1c {row['hba1c']}, SBP {int(row['systolic_bp'])}"


CHOICES = [_label(i, r) for i, r in sample.iterrows()]

# ---------------------------------------------------------------- logic
def load_patient(choice):
    row = sample.iloc[CHOICES.index(choice)]
    return [float(row[f]) for f in NUMERIC] + [bool(row[f]) for f in BINARY] + [row["note"]]


def explain(*values):
    num = dict(zip(NUMERIC, values[: len(NUMERIC)]))
    binv = dict(zip(BINARY, values[len(NUMERIC): len(NUMERIC) + len(BINARY)]))
    note = values[-1]
    row = {**{k: float(v) for k, v in num.items()}, **{k: int(bool(v)) for k, v in binv.items()}, "note": note}
    x = pd.DataFrame([row])[list(X.columns)]

    p = model.predict_proba(x)[0]
    pred = {CLASS_NAMES[0]: float(p[0]), CLASS_NAMES[1]: float(p[1])}

    res = explainer.explain(x, n=3)
    text = res.to_text().replace("\n", "\n\n")
    ch = res.changes()
    if len(ch):
        ch = ch.assign(feature=ch["feature"].map(lambda f: DISPLAY_NAMES.get(f, f)))
        ch = ch.round(2)

    sens = explainer.sensitivity(x, respect_constraints=True).sort_values(ascending=False)
    sens_df = pd.DataFrame(
        {
            "feature": [DISPLAY_NAMES.get(f, f) for f in sens.index],
            "max probability drop (changing this feature alone)": sens.round(3).values,
        }
    )
    return pred, text, ch, sens_df


# ---------------------------------------------------------------- UI
with gr.Blocks(title="clinexplain: counterfactual explanations") as demo:
    gr.Markdown(
        "# clinexplain: what would change this diagnosis?\n"
        "A multimodal model (lab values + clinical note) predicts 5-year "
        "cardiometabolic risk. The explainer finds the **smallest clinically "
        "plausible changes** that would change the prediction. Age and sex are "
        "never changed; the note is held fixed.\n\n"
        "**All patients are synthetic. Research demo only, not for clinical use.**"
    )
    with gr.Row():
        with gr.Column(scale=1):
            choice = gr.Dropdown(CHOICES, value=CHOICES[0], label="Sample patient")
            inputs = []
            for f in NUMERIC:
                c = explainer.constraints[f]
                lo, hi = float(X_train[f].min()), float(X_train[f].max())
                inputs.append(gr.Number(label=DISPLAY_NAMES[f], minimum=lo, maximum=hi))
            for f in BINARY:
                inputs.append(gr.Checkbox(label=DISPLAY_NAMES[f]))
            inputs.append(gr.Textbox(label="Clinical note", lines=2))
            btn = gr.Button("Explain prediction", variant="primary")
        with gr.Column(scale=2):
            pred_out = gr.Label(label="Prediction")
            text_out = gr.Markdown()
            changes_out = gr.Dataframe(label="Proposed changes")
            sens_out = gr.Dataframe(label="Counterfactual sensitivity")

    outputs = [pred_out, text_out, changes_out, sens_out]
    choice.change(load_patient, choice, inputs).then(explain, inputs, outputs)
    btn.click(explain, inputs, outputs)
    demo.load(load_patient, choice, inputs).then(explain, inputs, outputs)

if __name__ == "__main__":
    demo.launch()
