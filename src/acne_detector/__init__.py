"""Automated Acne Detection, Classification, and Severity Grading System."""

from .schema import (
    FEATURE_COLUMNS,
    FITZPATRICK_GROUPS,
    LESION_CLASSES,
    LESION_WEIGHTS,
    SEVERITY_GRADES,
    compute_clinical_severity,
)

__all__ = [
    "LESION_CLASSES",
    "LESION_WEIGHTS",
    "SEVERITY_GRADES",
    "FITZPATRICK_GROUPS",
    "FEATURE_COLUMNS",
    "compute_clinical_severity",
]
