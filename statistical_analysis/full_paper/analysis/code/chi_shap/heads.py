"""The three attribution heads of the hierarchical NGBoost, for SHAP / ALE / Friedman H.

Heads (``chi_ngboost/hierarchy.py``):

- ``mu``            — location head of the seed-mean model
- ``sigma_between`` — scale head of the seed-mean model
- ``sigma_within``  — RMS within-seed SD exp(m + v²) of the log σ_within,j model;
  for f0 the observed per-cell RMS (``WITHIN_HEAD_EMPIRICAL``), because the
  Normal on a bimodal log σ_within,j overstates the second moment

Explanations are evaluated on the 243-cell design grid, each cell once, so the
background and the explained sample are the balanced full factorial.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_NGB = Path(__file__).resolve().parents[1] / "chi_ngboost"
if str(_NGB) not in sys.path:
    # Appended so that ``common`` keeps resolving to chi_shap/common.py.
    sys.path.append(str(_NGB))

from hierarchy import (  # noqa: E402
    HEAD_LABELS,
    HEAD_SHORT,
    HEADS,
    SPREAD_WITHIN_METRICS_EXCLUDED,
    cell_grid,
    head_available,
    head_predictor,
    implied_variances,
    load_model,
    load_seed_table,
    predict_loc_scale,
)

__all__ = [
    "HEADS",
    "HEAD_LABELS",
    "HEAD_SHORT",
    "SPREAD_WITHIN_METRICS_EXCLUDED",
    "design_grid",
    "head_available",
    "head_predictor",
    "implied_variances",
    "load_model",
    "predict_loc_scale",
    "NOT_MODELLED_TEXT",
]

NOT_MODELLED_TEXT = "not modelled\n(f0 spread at\nfrequency\nresolution)"
_GRID_METRIC = "PGA_ratio"


def design_grid() -> pd.DataFrame:
    """243 cells × (cell, raw factors, z-scored features); identical for every metric."""
    return cell_grid(load_seed_table(_GRID_METRIC))


def grid_X(features: list[str] | tuple[str, ...]) -> np.ndarray:
    return design_grid()[list(features)].to_numpy(dtype=float)


def mark_not_modelled(ax, fontsize: float = 8.0) -> None:
    ax.text(
        0.5,
        0.5,
        NOT_MODELLED_TEXT,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=fontsize,
        color="0.4",
    )
    ax.tick_params(bottom=False, left=False, labelbottom=False, labelleft=False)
