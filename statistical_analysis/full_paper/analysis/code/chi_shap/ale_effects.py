"""1D ALE of the three hierarchical NGBoost heads, one figure per metric (Fig16).

Rows = μ (site average), σ_between (between seeds), σ_within (within seed), all
in units of log χ; columns = the five design factors. Every factor has three
experimental levels, so ALE is evaluated only at those levels and drawn as
markers (a line would imply a response between levels the design never
sampled). Evaluation sample: the 243-cell design grid. The f0 σ_within row is
the observed per-cell RMS.

Writes ``ale_<metric>.pdf``, ``ale_curves.csv`` and ``ale_effect_range.csv``
under ``figure_dir("chi_shap", "ale_effects")``.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    FEATURE_DISPLAY,
    METRICS,
    NGB_FEATURES,
    factor_levels,
    format_level,
    out_dir,
)
from heads import (  # noqa: E402
    HEAD_LABELS,
    HEADS,
    design_grid,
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
    factor_color,
    figsize,
    metric_label,
    save_figure,
)

warnings.filterwarnings("ignore")
apply_full_paper_style(auto_format=True, frame="open", grid=False)

MARKER_SIZE = 4.0


def ale_1d(predict_fn, X: np.ndarray, j: int) -> tuple[np.ndarray, np.ndarray]:
    """Centered ALE of feature column *j* at its observed (discrete) levels.

    Local effect between consecutive levels uses the rows at the upper level;
    effects accumulate from the lowest level and are centered by level counts.
    """
    xj = np.asarray(X[:, j], dtype=float)
    levels = np.unique(xj[np.isfinite(xj)])
    counts = np.array([np.sum(xj == v) for v in levels], dtype=float)
    effects = [0.0]
    for k in range(1, levels.size):
        mask = xj == levels[k]
        X_lo = X[mask].copy()
        X_hi = X[mask].copy()
        X_lo[:, j] = levels[k - 1]
        X_hi[:, j] = levels[k]
        effects.append(float(np.mean(predict_fn(X_hi) - predict_fn(X_lo))))
    ale = np.cumsum(effects)
    ale = ale - float(np.sum(ale * counts) / max(counts.sum(), 1.0))
    return levels, ale


def amplitude_table(tab: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    return (
        tab.groupby(by, as_index=False)["effect"]
        .agg(effect_min="min", effect_max="max")
        .assign(effect_range=lambda d: d["effect_max"] - d["effect_min"])
        .sort_values([*by[:-1], "effect_range"], ascending=[True] * (len(by) - 1) + [False])
    )


def grid_sample() -> tuple[np.ndarray, dict[str, np.ndarray]]:
    grid = design_grid()
    lv = factor_levels(grid)
    return grid[NGB_FEATURES].to_numpy(dtype=float), {f: lv[f][1] for f in NGB_FEATURES}


def head_curves(head: str, metric: str, X: np.ndarray, raw, rows: list) -> dict[str, np.ndarray]:
    fn = head_predictor(head, metric)
    curves = {}
    for j, feat in enumerate(NGB_FEATURES):
        lv, ale = ale_1d(fn, X, j)
        curves[feat] = ale
        rows.extend(
            {
                "metric": metric,
                "head": head,
                "feature": feat,
                "level_z": float(z),
                "level": float(r),
                "effect": float(e),
            }
            for z, r, e in zip(lv, raw[feat], ale)
        )
    return curves


def plot_heads(curves: dict[str, dict[str, np.ndarray]], raw, metric: str, out: Path) -> None:
    n = len(NGB_FEATURES)
    fig, axes = plt.subplots(
        len(HEADS),
        n,
        figsize=figsize(height=1.65 * len(HEADS) + 0.4),
        squeeze=False,
        sharey="row",
    )
    for r, head in enumerate(HEADS):
        for j, feat in enumerate(NGB_FEATURES):
            ax = axes[r, j]
            add_panel_label(ax, r * n + j, fontsize=LABEL_FONTSIZE)
            if j == 0:
                ax.set_ylabel(f"ALE on {HEAD_LABELS[head].split(' (')[0]}", fontsize=LABEL_FONTSIZE)
            if r == len(HEADS) - 1:
                ax.set_xlabel(FEATURE_DISPLAY[feat], fontsize=LABEL_FONTSIZE)
            if head not in curves:
                if j == n // 2:
                    mark_not_modelled(ax)
                else:
                    ax.set_xticks([])
                    ax.set_yticks([])
                for s in ax.spines.values():
                    s.set_visible(False)
                continue
            y = curves[head][feat]
            pos = np.arange(len(y))
            ax.plot(pos, y, ls="none", marker="o", ms=MARKER_SIZE, color=factor_color(feat))
            ax.axhline(0.0, color="0.55", lw=0.5, ls=":")
            ax.margins(y=0.22)
            ax.set_xticks(pos, [format_level(v) for v in raw[feat]], fontsize=TICK_LABELSIZE)
            ax.set_xlim(-0.5, len(y) - 0.5)
    fig.suptitle(
        f"{metric_label(metric, log=True)} — site average, between-seed and within-seed heads",
        fontsize=LABEL_FONTSIZE,
        y=0.995,
    )
    fig.tight_layout(pad=0.35, rect=(0, 0, 1, 0.965))
    save_figure(fig, f"ale_{metric}", out_dir=out)
    plt.close(fig)


def main() -> None:
    out = out_dir("ale_effects")
    X, raw = grid_sample()
    rows: list[dict] = []
    for metric in METRICS:
        curves = {}
        for head in HEADS:
            if head_available(head, metric):
                print(f"ALE {head} {metric} …")
                curves[head] = head_curves(head, metric, X, raw, rows)
        plot_heads(curves, raw, metric, out)
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "ale_curves.csv", index=False)
    amp = amplitude_table(tab, ["metric", "head", "feature"])
    amp.to_csv(out / "ale_effect_range.csv", index=False)
    (out / "ale_meta.json").write_text(
        json.dumps({"sample": "243-cell design grid", "heads": list(HEADS)}, indent=2),
        encoding="utf-8",
    )
    lines = [
        "# ALE of the three hierarchical heads (Fig16)",
        "",
        "## Definitions",
        "",
        r"- Heads: \(\mu\), \(\sigma_{\mathrm{between}}\) and \(\sigma_{\mathrm{within}}\), all in "
        r"units of \(\log\chi\) (\(\log\) = natural log).",
        "- 1D accumulated local effects at the three observed levels, centered by level "
        "counts, evaluated on the 243-cell grid. Markers only.",
        r"- f0 \(\sigma_{\mathrm{within}}\): observed per-cell RMS, since the Normal on its bimodal "
        r"\(\log\sigma_{\mathrm{within},j}\) overstates the second moment.",
        "",
        "## Effect amplitude (max − min over the three levels)",
        "",
        amp.to_markdown(index=False, floatfmt=".4f"),
        "",
    ]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
