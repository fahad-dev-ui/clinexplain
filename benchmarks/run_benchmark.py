"""Reproducible benchmark: clinexplain vs DiCE, SHAP and LIME.

Two comparisons, each like-for-like:

1. Counterfactuals: clinexplain vs DiCE (random and genetic search)
   metrics: validity, proximity, sparsity, plausibility, diversity, runtime
2. Feature attributions: clinexplain counterfactual sensitivity vs SHAP and
   LIME
   metrics: deletion faithfulness (top-3), stability under small noise

Datasets (no credentials needed, so anyone can rerun this):
  * synthetic  - simulated cardiometabolic cohort (tabular part)
  * breast     - Wisconsin Diagnostic Breast Cancer (scikit-learn)

Usage:
    pip install -e ".[benchmark]"
    python benchmarks/run_benchmark.py --n-instances 30
Results are written to benchmarks/results/.
"""

from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from clinexplain import (
    ConstraintSet,
    CounterfactualExplainer,
    load_breast_cancer_diagnosis,
    make_synthetic_clinical,
)
from clinexplain import metrics as M
from clinexplain.datasets import TABULAR_FEATURES

warnings.filterwarnings("ignore")
OUT = Path(__file__).parent / "results"


def load(name):
    if name == "synthetic":
        df = make_synthetic_clinical(3000, random_state=0).drop(columns="note")
        return df, "event", TABULAR_FEATURES, ["age", "sex_male"]
    df = load_breast_cancer_diagnosis()
    feats = [c for c in df.columns if c != "malignant"]
    return df, "malignant", feats, []


def counterfactual_benchmark(name, model, Xtr, ytr, Xq, feats, immutable, n_cf, seed):
    cs = ConstraintSet.from_data(Xtr, feats, immutable)
    scale = M.feature_scale(Xtr, feats)
    mutable = [f for f in feats if f not in immutable]
    rows = []

    def record(method, x, cfs, tidx, secs):
        pl = M.plausibility(cfs, Xtr, feats, scale)
        rows.append(
            dict(
                dataset=name,
                method=method,
                found=float(len(cfs) > 0),
                validity=M.validity(model, cfs, tidx) if len(cfs) else 0.0,
                proximity=M.proximity(x, cfs, feats, scale),
                sparsity=M.sparsity(x, cfs, feats),
                in_range=pl["in_range"],
                nn_distance=pl["nn_distance"],
                diversity=M.diversity(cfs, feats, scale),
                seconds=secs,
            )
        )

    # clinexplain
    ex = CounterfactualExplainer(model, Xtr, feats, immutable=immutable, constraints=cs)
    for i in range(len(Xq)):
        x = Xq.iloc[[i]]
        tidx = 1 - int(np.argmax(model.predict_proba(x)[0]))
        t = time.perf_counter()
        res = ex.explain(x, n=n_cf)
        record("clinexplain", x.iloc[0], res.counterfactuals[feats], tidx, time.perf_counter() - t)

    # DiCE
    import dice_ml

    d = dice_ml.Data(
        dataframe=pd.concat([Xtr, ytr.rename("y")], axis=1),
        continuous_features=feats,
        outcome_name="y",
    )
    m = dice_ml.Model(model=model, backend="sklearn")
    ranges = {f: [cs[f].min_value, cs[f].max_value] for f in mutable}
    for method in ("random", "genetic"):
        dice = dice_ml.Dice(d, m, method=method)
        for i in range(len(Xq)):
            x = Xq.iloc[[i]]
            tidx = 1 - int(np.argmax(model.predict_proba(x)[0]))
            t = time.perf_counter()
            try:
                r = dice.generate_counterfactuals(
                    x, total_CFs=n_cf, desired_class="opposite",
                    features_to_vary=mutable, permitted_range=ranges,
                    random_seed=seed, verbose=False,
                ) if method == "random" else dice.generate_counterfactuals(
                    x, total_CFs=n_cf, desired_class="opposite",
                    features_to_vary=mutable, permitted_range=ranges, verbose=False,
                )
                cfs = r.cf_examples_list[0].final_cfs_df
                cfs = cfs[feats].astype(float) if cfs is not None else Xq.iloc[0:0]
            except Exception:
                cfs = Xq.iloc[0:0]
            record(f"DiCE ({method})", x.iloc[0], cfs, tidx, time.perf_counter() - t)
    return pd.DataFrame(rows)


def attribution_benchmark(name, model, Xtr, ytr, Xq, feats, immutable, seed):
    import shap
    from lime.lime_tabular import LimeTabularExplainer

    scale = M.feature_scale(Xtr, feats)
    cont = [f for f in feats if Xtr[f].nunique() > 2]
    # contrastive baseline: a patient predicted as class c has its top
    # features reset to the median of training patients of the other class
    pred = model.predict(Xtr)
    baseline = {c: Xtr[pred != model.classes_[c]][feats].median() for c in (0, 1)}
    rng = np.random.default_rng(seed)

    ex = CounterfactualExplainer(model, Xtr, feats, immutable=immutable)
    tree = shap.TreeExplainer(model)
    lime_ex = LimeTabularExplainer(
        Xtr[feats].to_numpy(float), feature_names=feats, mode="classification",
        discretize_continuous=True, random_state=seed,
    )
    predict = lambda a: model.predict_proba(pd.DataFrame(a, columns=feats))  # noqa: E731

    def f_ours(x):
        return ex.sensitivity(x, respect_constraints=False)

    def f_shap(x):
        return pd.Series(np.asarray(tree.shap_values(x[feats])).reshape(-1)[: len(feats)], index=feats)

    def f_lime(x):
        cls = int(np.argmax(model.predict_proba(x)[0]))
        e = lime_ex.explain_instance(
            x[feats].iloc[0].to_numpy(float), predict, num_features=len(feats),
            labels=(cls,), num_samples=1000,
        )
        w = dict(e.as_map()[cls])
        return pd.Series([w.get(j, 0.0) for j in range(len(feats))], index=feats)

    def f_random(x):
        return pd.Series(rng.random(len(feats)), index=feats)

    rows = []
    for method, fn in [
        ("clinexplain sensitivity", f_ours),
        ("SHAP (TreeExplainer)", f_shap),
        ("LIME", f_lime),
        ("random (control)", f_random),
    ]:
        t = time.perf_counter()
        A = pd.DataFrame([fn(Xq.iloc[[i]]) for i in range(len(Xq))], columns=feats)
        secs = (time.perf_counter() - t) / len(Xq)
        rows.append(
            dict(
                dataset=name,
                method=method,
                faithfulness_top3=M.deletion_faithfulness(model, Xq, A, baseline, k=3),
                stability=(
                    M.stability(fn, Xq, cont, scale, random_state=seed)
                    if method != "random (control)" else float("nan")
                ),
                seconds_per_patient=secs,
            )
        )
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-instances", type=int, default=30)
    ap.add_argument("--n-cf", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    cf_all, attr_all, perf = [], [], []
    for name in ("synthetic", "breast"):
        df, target, feats, immutable = load(name)
        X, y = df[feats], df[target]
        Xtr, Xte, ytr, yte = train_test_split(
            X, y, test_size=0.25, random_state=args.seed, stratify=y
        )
        model = GradientBoostingClassifier(random_state=args.seed).fit(Xtr, ytr)
        auc = roc_auc_score(yte, model.predict_proba(Xte)[:, 1])
        perf.append(dict(dataset=name, n=len(df), features=len(feats), test_auc=round(auc, 3)))
        Xq = Xte.sample(args.n_instances, random_state=args.seed)
        print(f"[{name}] AUC={auc:.3f}; counterfactuals...", flush=True)
        cf_all.append(counterfactual_benchmark(name, model, Xtr, ytr, Xq, feats, immutable, args.n_cf, args.seed))
        print(f"[{name}] attributions...", flush=True)
        attr_all.append(attribution_benchmark(name, model, Xtr, ytr, Xq, feats, immutable, args.seed))

    cf = pd.concat(cf_all)
    cf.to_csv(OUT / "counterfactual_per_patient.csv", index=False)
    cf_sum = cf.groupby(["dataset", "method"]).mean(numeric_only=True).round(3).reset_index()
    attr = pd.concat(attr_all).round(3)
    cf_sum.to_csv(OUT / "counterfactual_summary.csv", index=False)
    attr.to_csv(OUT / "attribution_summary.csv", index=False)
    pd.DataFrame(perf).to_csv(OUT / "models.csv", index=False)

    md = [
        "# Benchmark results",
        "",
        f"{args.n_instances} test patients per dataset, {args.n_cf} counterfactuals each, seed {args.seed}.",
        "",
        "## Models",
        "",
        pd.DataFrame(perf).to_markdown(index=False),
        "",
        "## Counterfactuals",
        "",
        "Higher is better: found, validity, in_range, diversity. Lower is better: proximity, sparsity, nn_distance, seconds.",
        "",
        cf_sum.to_markdown(index=False),
        "",
        "## Feature attributions",
        "",
        "Higher is better: faithfulness_top3 (drop in predicted-class probability when the top-3 features are reset to the other class's median), stability (Spearman rank correlation under small noise). The random control shows the faithfulness of picking features at random.",
        "",
        attr.to_markdown(index=False),
        "",
    ]
    (OUT / "RESULTS.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
