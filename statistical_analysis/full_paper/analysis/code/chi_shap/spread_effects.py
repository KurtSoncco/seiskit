"""Appendix: SHAP and ALE of the node-wise spread model (target \\(\\log\\sigma_{\\mathrm{nodes},i}\\)).

\\(\\sigma_{\\mathrm{nodes},i}\\) is the SD of \\(\\log\\chi\\) over the seeds at node \\(i\\).
For a laterally stationary field its mean square restates the total variance
\\(\\sigma^2\\), so this model is appendix material; the main text uses the
hierarchy (``heads.py``).

- ``spread_between_beeswarm.pdf`` — exact SHAP of the location head
  \\(\\mathrm{E}[\\log\\sigma_{\\mathrm{nodes},i}]\\) (row 1) and the log of its scale head
  (row 2) × metrics, on the 243-cell grid.
- ``ale_spread_between.pdf`` — ALE of the location head at the three factor
  levels, rows = metrics, columns = factors.

Writes ``figure_dir("chi_shap", "spread_effects")``; ``--force`` recomputes SHAP.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ale_effects import MARKER_SIZE, ale_1d, amplitude_table, grid_sample  # noqa: E402
from common import (  # noqa: E402
    FEATURE_DISPLAY,
    METRICS,
    NGB_FEATURES,
    format_level,
    importance_table,
    out_dir,
    spread_model_path,
)
from heads import predict_loc_scale  # noqa: E402
from shap_beeswarm import plot_beeswarm  # noqa: E402
from shap_ngboost import exact_shap  # noqa: E402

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

FORCE = "--force" in sys.argv
ROWS = (
    ("mu_B", r"$\mathrm{E}[\log\sigma_{\mathrm{nodes},i}]$"),
    ("log_sigma_B", r"$\log\mathrm{SD}[\log\sigma_{\mathrm{nodes},i}]$"),
)


def _key(head: str, metric: str) -> str:
    return f"{head}__{metric}"


def load_between(metric: str):
    path = spread_model_path("between", metric)
    if not path.is_file():
        raise FileNotFoundError(f"Missing spread model: {path}. Run train_spread.py first.")
    return joblib.load(path)


def predictors(metric: str) -> dict:
    m = load_between(metric)
    return {
        "mu_B": lambda X, m=m: predict_loc_scale(m, X)[0],
        "log_sigma_B": lambda X, m=m: np.log(predict_loc_scale(m, X)[1]),
    }


def shap_store(X: np.ndarray, out: Path) -> dict[str, np.ndarray]:
    cache = out / "shap_values_cache.npz"
    wanted = [_key(h, m) for h, _ in ROWS for m in METRICS]
    if not FORCE and cache.is_file():
        data = np.load(cache, allow_pickle=False)
        if all(k in data.files for k in wanted):
            return {k: np.asarray(data[k]) for k in wanted}
    store = {}
    for metric in METRICS:
        for head, fn in predictors(metric).items():
            print(f"exact SHAP spread-between {head} {metric} …")
            store[_key(head, metric)] = exact_shap(fn, X)[0]
    np.savez_compressed(cache, **store)
    return store


def main() -> None:
    out = out_dir("spread_effects")
    X, raw = grid_sample()
    store = shap_store(X, out)
    plot_beeswarm(
        store,
        X,
        out=out,
        rows=ROWS,
        stem="spread_between_beeswarm",
        key_fn=_key,
        available=lambda h, m: True,
    )
    imp = pd.concat(
        [
            importance_table(
                store[_key(h, m)], NGB_FEATURES, metric=m, model="spread_between", target=h
            )
            for h, _ in ROWS
            for m in METRICS
        ],
        ignore_index=True,
    )
    imp.to_csv(out / "spread_between_shap_importance.csv", index=False)

    rows = []
    for metric in METRICS:
        fn = predictors(metric)["mu_B"]
        for j, feat in enumerate(NGB_FEATURES):
            lv, ale = ale_1d(fn, X, j)
            rows.extend(
                {"metric": metric, "feature": feat, "level": float(r), "effect": float(e)}
                for r, e in zip(raw[feat], ale)
            )
    ale_tab = pd.DataFrame(rows)
    ale_tab.to_csv(out / "ale_spread_between_curves.csv", index=False)
    amp = amplitude_table(ale_tab, ["metric", "feature"])
    amp.to_csv(out / "ale_spread_between_range.csv", index=False)

    n = len(NGB_FEATURES)
    fig, axes = plt.subplots(
        len(METRICS), n, figsize=figsize(height=6.2), squeeze=False, sharey="row"
    )
    for r, metric in enumerate(METRICS):
        for j, feat in enumerate(NGB_FEATURES):
            ax = axes[r, j]
            y = ale_tab[(ale_tab["metric"] == metric) & (ale_tab["feature"] == feat)]["effect"]
            pos = np.arange(len(y))
            ax.plot(pos, y, ls="none", marker="s", ms=MARKER_SIZE, color=factor_color(feat))
            ax.axhline(0.0, color="0.55", lw=0.5, ls=":")
            ax.margins(y=0.2)
            ax.set_xticks(pos, [format_level(v) for v in raw[feat]], fontsize=TICK_LABELSIZE)
            ax.set_xlim(-0.5, len(y) - 0.5)
            if r == len(METRICS) - 1:
                ax.set_xlabel(FEATURE_DISPLAY[feat], fontsize=LABEL_FONTSIZE)
            if j == 0:
                ax.set_ylabel(
                    f"{metric_label(metric, log=True)}\nALE on "
                    + r"$\mathrm{E}[\log\sigma_{\mathrm{nodes},i}]$",
                    fontsize=LABEL_FONTSIZE,
                )
            add_panel_label(ax, r * n + j, fontsize=LABEL_FONTSIZE)
    fig.tight_layout(pad=0.35)
    save_figure(fig, "ale_spread_between", out_dir=out)
    plt.close(fig)

    lines = [
        "# Appendix: node-wise spread model (log σ_nodes,i)",
        "",
        r"- Model: Normal NGBoost on \(\log\sigma_{\mathrm{nodes},i}\), the SD of \(\log\chi\) over "
        "the seeds at node i (rows = cell × node); see `chi_ngboost/spread/between`.",
        r"- For a laterally stationary field the mean of \(\sigma^2_{\mathrm{nodes},i}\) is "
        r"\(\approx\sigma^2\); appendix only.",
        "- Exact SHAP and ALE on the 243-cell grid.",
        "",
        "## ALE amplitude of E[log σ_nodes,i] (max − min over the three levels)",
        "",
        amp.to_markdown(index=False, floatfmt=".3f"),
        "",
    ]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
