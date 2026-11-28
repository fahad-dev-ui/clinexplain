"""clinexplain: counterfactual explanations for clinical machine learning.

Explain a diagnostic model's prediction by showing the smallest clinically
plausible changes that would change it.

>>> from clinexplain import CounterfactualExplainer
"""

from .constraints import ConstraintSet, FeatureConstraint
from .counterfactual import CounterfactualExplainer, CounterfactualResult
from .datasets import load_breast_cancer_diagnosis, make_synthetic_clinical
from .models import make_multimodal_pipeline

__all__ = [
    "ConstraintSet",
    "CounterfactualExplainer",
    "CounterfactualResult",
    "FeatureConstraint",
    "load_breast_cancer_diagnosis",
    "make_multimodal_pipeline",
    "make_synthetic_clinical",
]

__version__ = "0.1.0"
