"""Exact interventional SHAP of the three hierarchical NGBoost heads.

Heads (``heads.py``): μ (seed-mean location), σ_between (seed-mean scale) and
σ_within (RMS within-seed SD of the log σ_within,j model; observed per-cell RMS for f0),
all in units of log χ. Each head is explained on the 243-cell design grid with
the same grid as background, so every factor combination enters once. With five
features the Shapley values are exact (2^5 coalitions).

SHAP is additive on the scale of the head. Because σ_between is explained
directly (not its log), a Normal quantile \\(q_\\tau=\\mu+z_\\tau\\sigma\\) obeys
\\(\\mathrm{SHAP}(q_\\tau)=\\mathrm{SHAP}(\\mu)+z_\\tau\\,\\mathrm{SHAP}(\\sigma_{\\mathrm{between}})\\).

Writes ``figure_dir("chi_shap", "shap_heads")``: ``shap_values.npz`` (cache
read by the beeswarm), ``shap_importance.csv``, ``summary.md``. ``--force``
recomputes.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import shap

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import METRICS, NGB_FEATURES, importance_table, out_dir  # noqa: E402
from heads import HEADS, design_grid, head_available, head_predictor  # noqa: E402

warnings.filterwarnings("ignore")

FORCE = "--force" in sys.argv
CACHE_NAME = "shap_values.npz"


def cache_key(head: str, metric: str) -> str:
    return f"{head}__{metric}"


def exact_shap(predict_fn, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    masker = shap.maskers.Independent(X, max_samples=len(X))
    explainer = shap.explainers.Exact(predict_fn, masker)
    exp = explainer(X)
    return np.asarray(exp.values, dtype=float), np.asarray(exp.base_values, dtype=float)


def load_or_compute() -> tuple[dict[str, np.ndarray], np.ndarray]:
    """{cache_key: SHAP (243 × 5)} and the explained grid X (z-scored)."""
    out = out_dir("shap_heads")
    cache = out / CACHE_NAME
    wanted = [cache_key(h, m) for h in HEADS for m in METRICS if head_available(h, m)]
    if not FORCE and cache.is_file():
        data = np.load(cache, allow_pickle=False)
        if all(k in data.files for k in [*wanted, "X"]):
            return {k: np.asarray(data[k]) for k in wanted}, np.asarray(data["X"])
    X = design_grid()[NGB_FEATURES].to_numpy(dtype=float)
    store, base = {}, {}
    for head in HEADS:
        for metric in METRICS:
            if not head_available(head, metric):
                continue
            print(f"exact SHAP {head} {metric} …")
            sv, bv = exact_shap(head_predictor(head, metric), X)
            store[cache_key(head, metric)] = sv
            base[cache_key(head, metric)] = float(np.mean(bv))
    np.savez_compressed(cache, X=X, **store)
    (out / "base_values.json").write_text(json.dumps(base, indent=2), encoding="utf-8")
    return store, X


def main() -> None:
    out = out_dir("shap_heads")
    store, X = load_or_compute()
    tabs = []
    for head in HEADS:
        for metric in METRICS:
            if head_available(head, metric):
                tabs.append(
                    importance_table(
                        store[cache_key(head, metric)],
                        NGB_FEATURES,
                        metric=metric,
                        model="ngboost_hier",
                        target=head,
                    )
                )
    imp = pd.concat(tabs, ignore_index=True)
    imp.to_csv(out / "shap_importance.csv", index=False)
    rank = imp.pivot_table(index=["target", "feature"], columns="metric", values="rank")
    rank = rank.reindex(columns=[m for m in METRICS if m in rank.columns]).reset_index()
    lines = [
        "# SHAP of the three hierarchical NGBoost heads",
        "",
        "## Definitions",
        "",
        r"- Heads: \(\mu\) (seed-mean location), \(\sigma_{\mathrm{between}}\) (seed-mean scale), "
        r"\(\sigma_{\mathrm{within}}=\exp(m+v^2)\) (RMS within-seed SD from the "
        r"\(\log\sigma_{\mathrm{within},j}\) model). All in units of \(\log\chi\). "
        r"f0 has no \(\sigma_{\mathrm{within}}\) head.",
        "- Explained sample and background: the 243-cell design grid (balanced full factorial).",
        "- Exact interventional Shapley values (five features, 2^5 coalitions).",
        r"- Additivity holds on the scale of each head, so "
        r"\(\mathrm{SHAP}(q_\tau)=\mathrm{SHAP}(\mu)+z_\tau\mathrm{SHAP}(\sigma_{\mathrm{between}})\).",
        "",
        "## Rank of mean |SHAP| (1 = most important)",
        "",
        rank.to_markdown(index=False, floatfmt=".0f"),
        "",
        "## Mean |SHAP|",
        "",
        imp.sort_values(["target", "metric", "rank"]).to_markdown(index=False, floatfmt=".4f"),
        "",
    ]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
