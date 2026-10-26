"""1D ALE of the two dispersions on their natural scale (Fig18).

Both are standard deviations of \\(\\log\\chi\\), so they share one axis:

- \\(\\sigma_{\\mathrm{between}}\\) — scale head of the seed-mean model (between-seed SD
  of the 200 m footprint average);
- \\(\\sigma_{\\mathrm{within}}=\\exp(m+v^2)\\) — RMS within-seed SD from the location
  *and* scale of the \\(\\log\\sigma_{\\mathrm{within},j}\\) model, the quantity that
  enters \\(\\sigma^2=\\sigma^2_{\\mathrm{within}}+\\sigma^2_{\\mathrm{between}}\\).

One 5×5 figure: rows = metrics, columns = design factors; circles =
σ_between, squares = σ_within (f0: observed per-cell RMS). A Normal has one scale, so
these are symmetric dispersions; no quantile ALE is drawn. Evaluation sample:
the 243-cell grid.

Writes ``figure_dir("chi_shap", "ale_dispersion")``.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ale_effects import MARKER_SIZE, ale_1d, amplitude_table, grid_sample  # noqa: E402
from common import FEATURE_DISPLAY, METRICS, NGB_FEATURES, format_level, out_dir  # noqa: E402
from heads import head_available, head_predictor, load_model, predict_loc_scale  # noqa: E402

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

TARGETS = {
    "sigma_mu": {"marker": "o", "label": r"$\sigma_{\mathrm{between}}$ (between seeds)"},
    "sigma_W_rms": {"marker": "s", "label": r"$\sigma_{\mathrm{within}}$ (within seed)"},
}


def predictors(metric: str) -> dict:
    sm = load_model("seed_mean", metric)
    out = {"sigma_mu": lambda X, m=sm: predict_loc_scale(m, X)[1]}
    if head_available("sigma_within", metric):
        out["sigma_W_rms"] = head_predictor("sigma_within", metric)
    return out


def main() -> None:
    out = out_dir("ale_dispersion")
    X, raw = grid_sample()
    rows = []
    level_rows = []
    for metric in METRICS:
        fns = predictors(metric)
        for tag, fn in fns.items():
            print(f"ALE {tag} {metric} …")
            vals = fn(X)
            level_rows.append({"metric": metric, "target": tag, "grid_mean": float(np.mean(vals))})
            for j, feat in enumerate(NGB_FEATURES):
                lv, ale = ale_1d(fn, X, j)
                rows.extend(
                    {
                        "metric": metric,
                        "target": tag,
                        "feature": feat,
                        "level_z": float(z),
                        "level": float(r),
                        "effect": float(e),
                    }
                    for z, r, e in zip(lv, raw[feat], ale)
                )
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "ale_dispersion_curves.csv", index=False)
    amp = amplitude_table(tab, ["metric", "target", "feature"])
    amp.to_csv(out / "ale_dispersion_effect_range.csv", index=False)
    means = pd.DataFrame(level_rows)

    n = len(NGB_FEATURES)
    fig, axes = plt.subplots(
        len(METRICS), n, figsize=figsize(height=6.4), squeeze=False, sharey="row"
    )
    offset = {"sigma_mu": -0.12, "sigma_W_rms": 0.12}
    for r, metric in enumerate(METRICS):
        for j, feat in enumerate(NGB_FEATURES):
            ax = axes[r, j]
            sub = tab[(tab["metric"] == metric) & (tab["feature"] == feat)]
            for tag, spec in TARGETS.items():
                s = sub[sub["target"] == tag]
                if s.empty:
                    continue
                pos = np.arange(len(s)) + offset[tag]
                ax.plot(
                    pos,
                    s["effect"].to_numpy(),
                    ls="none",
                    marker=spec["marker"],
                    ms=MARKER_SIZE,
                    color=factor_color(feat),
                    mfc=factor_color(feat) if tag == "sigma_mu" else "white",
                )
            ax.axhline(0.0, color="0.55", lw=0.5, ls=":")
            ax.margins(y=0.2)
            ax.set_xticks(range(3), [format_level(v) for v in raw[feat]], fontsize=TICK_LABELSIZE)
            ax.set_xlim(-0.5, 2.5)
            if r == len(METRICS) - 1:
                ax.set_xlabel(FEATURE_DISPLAY[feat], fontsize=LABEL_FONTSIZE)
            if j == 0:
                ax.set_ylabel(
                    f"{metric_label(metric, log=True)}\nALE on SD", fontsize=LABEL_FONTSIZE
                )
            add_panel_label(ax, r * n + j, fontsize=LABEL_FONTSIZE)
    handles = [
        Line2D(
            [0],
            [0],
            ls="none",
            marker=s["marker"],
            color="0.25",
            mfc="0.25" if t == "sigma_mu" else "white",
            ms=MARKER_SIZE,
            label=s["label"],
        )
        for t, s in TARGETS.items()
    ]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, fontsize=LABEL_FONTSIZE)
    fig.tight_layout(pad=0.35, rect=(0, 0, 1, 0.965))
    save_figure(fig, "ale_dispersion", out_dir=out)
    plt.close(fig)

    (out / "ale_dispersion_meta.json").write_text(
        json.dumps({"sample": "243-cell design grid", "targets": list(TARGETS)}, indent=2),
        encoding="utf-8",
    )
    lines = [
        "# ALE of the two dispersions, natural scale (Fig18)",
        "",
        "## Definitions",
        "",
        r"- \(\sigma_{\mathrm{between}}\): scale head of the seed-mean model (between-seed SD of "
        "the 200 m footprint average).",
        r"- \(\sigma_{\mathrm{within}}=\exp(m+v^2)\): RMS within-seed SD from the "
        r"\(\log\sigma_{\mathrm{within},j}\) model (\(m\) = location, \(v\) = scale). f0: observed per-cell RMS, since the "
        r"Normal on its bimodal \(\log\sigma_{\mathrm{within},j}\) overstates the second moment.",
        "- Both in units of log χ; ALE at the three levels on the 243-cell grid.",
        "- A Normal has one scale; no quantile ALE is drawn.",
        "",
        "## Grid-mean level of each dispersion",
        "",
        means.to_markdown(index=False, floatfmt=".4f"),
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
