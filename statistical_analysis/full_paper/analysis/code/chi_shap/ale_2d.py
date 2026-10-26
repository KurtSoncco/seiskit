"""2D ALE of the three hierarchical heads on the observed 3×3 level grids (Fig20).

Pairs: (rH_z, CoV_z), (Vs1_z, Height_z). Rows = μ, σ_between, σ_within;
columns = pairs. Both factors have three experimental levels, so each surface
is a discrete 3×3 grid (no interpolation). Evaluation sample: the 243-cell
grid. The f0 σ_within row is the observed per-cell RMS.

Writes ``ale_2d_<metric>.pdf`` and ``ale_2d_surfaces.csv`` under
``figure_dir("chi_shap", "ale_2d")``.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ale_effects import grid_sample  # noqa: E402
from common import METRICS, NGB_FEATURES, format_level, out_dir  # noqa: E402
from heads import (  # noqa: E402
    HEAD_SHORT,
    HEADS,
    head_available,
    head_predictor,
    mark_not_modelled,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from config import (  # noqa: E402
    LABEL_FONTSIZE,
    TICK_LABELSIZE,
    add_panel_label,
    apply_full_paper_style,
    figsize,
    metric_label,
    save_figure,
)

from seiskit.plot_config import get_crameri_cmap  # noqa: E402

warnings.filterwarnings("ignore")
apply_full_paper_style(auto_format=True, frame="open", grid=False)

PAIRS = (
    ("rH_z", "CoV_z", r"$r_h$", "CoV"),
    ("Vs1_z", "Height_z", r"$V_{s1}$", r"$H$"),
)


def ale_2d(predict_fn, X: np.ndarray, j: int, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Centered second-order ALE on the discrete level grid of columns *j*, *k*.

    Returns (levels_j, levels_k, effect) with effect shape (n_j, n_k); the
    lowest row/column accumulate from zero before count-weighted centering.
    """
    xj = np.asarray(X[:, j], dtype=float)
    xk = np.asarray(X[:, k], dtype=float)
    lj = np.unique(xj[np.isfinite(xj)])
    lk = np.unique(xk[np.isfinite(xk)])
    nj, nk = lj.size, lk.size
    counts = np.array([[np.sum((xj == a) & (xk == b)) for b in lk] for a in lj], dtype=float)
    local = np.zeros((nj, nk), dtype=float)
    for a in range(1, nj):
        for b in range(1, nk):
            mask = (xj == lj[a]) & (xk == lk[b])
            if not np.any(mask):
                continue
            Xm = X[mask]
            corners = {}
            for da in (0, 1):
                for db in (0, 1):
                    Xc = Xm.copy()
                    Xc[:, j] = lj[a - da]
                    Xc[:, k] = lk[b - db]
                    corners[(da, db)] = predict_fn(Xc)
            delta = corners[(0, 0)] - corners[(1, 0)] - corners[(0, 1)] + corners[(1, 1)]
            local[a, b] = float(np.mean(delta))
    ale = np.cumsum(np.cumsum(local, axis=0), axis=1)
    ale = ale - float(np.sum(ale * counts) / max(counts.sum(), 1.0))
    return lj, lk, ale


def _surface_panel(fig, ax, Z: np.ndarray, raw, fj: str, fk: str, lab_j: str, lab_k: str) -> None:
    cmap = get_crameri_cmap("vik")
    vmax = max(float(np.max(np.abs(Z))), 1e-6)
    im = ax.imshow(
        Z,
        cmap=cmap,
        norm=TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax),
        origin="lower",
        aspect="auto",
        interpolation="nearest",
    )
    for a in range(Z.shape[0]):
        for b in range(Z.shape[1]):
            ax.text(
                b,
                a,
                f"{Z[a, b]:.3f}",
                ha="center",
                va="center",
                fontsize=TICK_LABELSIZE,
                color="white" if abs(Z[a, b]) > 0.6 * vmax else "0.1",
            )
    ax.set_xticks(range(Z.shape[1]), [format_level(v) for v in raw[fk]], fontsize=TICK_LABELSIZE)
    ax.set_yticks(range(Z.shape[0]), [format_level(v) for v in raw[fj]], fontsize=TICK_LABELSIZE)
    ax.set_xlabel(lab_k, fontsize=LABEL_FONTSIZE)
    ax.set_ylabel(lab_j, fontsize=LABEL_FONTSIZE)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=TICK_LABELSIZE)


def main() -> None:
    out = out_dir("ale_2d")
    X, raw = grid_sample()
    feat_idx = {f: i for i, f in enumerate(NGB_FEATURES)}
    rows = []
    for metric in METRICS:
        fig, axes = plt.subplots(len(HEADS), len(PAIRS), figsize=figsize(height=6.2), squeeze=False)
        for r, head in enumerate(HEADS):
            fn = head_predictor(head, metric) if head_available(head, metric) else None
            for c, (fj, fk, lab_j, lab_k) in enumerate(PAIRS):
                ax = axes[r, c]
                add_panel_label(ax, r * len(PAIRS) + c)
                if c == 0:
                    ax.annotate(
                        HEAD_SHORT[head],
                        xy=(-0.42, 0.5),
                        xycoords="axes fraction",
                        rotation=90,
                        ha="center",
                        va="center",
                        fontsize=LABEL_FONTSIZE,
                    )
                if fn is None:
                    mark_not_modelled(ax)
                    continue
                print(f"2D ALE {head} {metric} {fj}×{fk} …")
                _, _, Z = ale_2d(fn, X, feat_idx[fj], feat_idx[fk])
                _surface_panel(fig, ax, Z, raw, fj, fk, lab_j, lab_k)
                rows.extend(
                    {
                        "metric": metric,
                        "head": head,
                        "feature_i": fj,
                        "feature_j": fk,
                        "level_i": float(vj),
                        "level_j": float(vk),
                        "effect": float(Z[a, b]),
                    }
                    for a, vj in enumerate(raw[fj])
                    for b, vk in enumerate(raw[fk])
                )
        fig.suptitle(
            f"{metric_label(metric, log=True)} — second-order ALE", fontsize=LABEL_FONTSIZE, y=0.995
        )
        fig.tight_layout(pad=0.4, rect=(0.03, 0, 1, 0.97))
        save_figure(fig, f"ale_2d_{metric}", out_dir=out)
        plt.close(fig)

    tab = pd.DataFrame(rows)
    tab.to_csv(out / "ale_2d_surfaces.csv", index=False)
    amp = (
        tab.groupby(["metric", "head", "feature_i", "feature_j"])["effect"]
        .agg(lambda v: float(v.max() - v.min()))
        .rename("effect_range")
        .reset_index()
    )
    amp.to_csv(out / "ale_2d_range.csv", index=False)
    meta = {
        "sample": "243-cell design grid",
        "pairs": [list(p[:2]) for p in PAIRS],
        "heads": list(HEADS),
    }
    (out / "ale_2d_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    lines = [
        "# 2D ALE of the three hierarchical heads (Fig20)",
        "",
        r"- Pairs: \(r_h\times\)CoV, \(V_{s1}\times H\). Rows: \(\mu\), \(\sigma_{\mathrm{between}}\), "
        r"\(\sigma_{\mathrm{within}}\) (f0: observed per-cell RMS), all in units of \(\log\chi\).",
        "- Second-order ALE (interaction part only) on the 3×3 observed level grid; no "
        "interpolation.",
        "",
        "## Range of the second-order effect",
        "",
        amp.to_markdown(index=False, floatfmt=".4f"),
        "",
    ]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
