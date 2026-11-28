"""Multimodal model helpers.

``make_multimodal_pipeline`` fuses three kinds of input into one
scikit-learn model that accepts a raw pandas DataFrame:

* numeric EHR values (labs, vitals)        -> standardised
* binary indicators (sex, smoker, ...)     -> passed through
* free-text clinical notes                 -> TF-IDF features
* precomputed embeddings (e.g. imaging)    -> passed through

Because the pipeline takes the raw DataFrame, the counterfactual explainer
can change interpretable values while notes and embeddings stay fixed.
"""

from __future__ import annotations

from typing import Optional, Sequence

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def make_multimodal_pipeline(
    numeric: Sequence[str],
    binary: Sequence[str] = (),
    text: Optional[str] = None,
    embeddings: Sequence[str] = (),
    estimator=None,
    random_state: int = 0,
) -> Pipeline:
    """Build a fusion pipeline for tabular + text (+ embedding) data."""
    transformers = [("numeric", StandardScaler(), list(numeric))]
    if binary:
        transformers.append(("binary", "passthrough", list(binary)))
    if embeddings:
        transformers.append(("embeddings", "passthrough", list(embeddings)))
    if text:
        transformers.append(
            ("text", TfidfVectorizer(ngram_range=(1, 2), min_df=2), text)
        )
    pre = ColumnTransformer(transformers, sparse_threshold=0.0)
    if estimator is None:
        estimator = GradientBoostingClassifier(random_state=random_state)
    return Pipeline([("features", pre), ("model", estimator)])
