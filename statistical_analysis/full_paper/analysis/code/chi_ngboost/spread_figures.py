"""Descriptive figures for the spread models.

Reads the spread tables (``load_spread``) and the ``train_spread.py`` outputs.
Writes under ``figure_dir("chi_ngboost", "spread", "figures")``:

- ``spread_by_factor_within.pdf`` / ``spread_by_factor_between.pdf`` — per
  replicate geometric-mean spread at each factor level (box) and model
  \\(\\exp\\hat m\\) (marker). f0 has no within-seed spread model (frequency
  resolution), so its within-seed row is left empty.
- ``sB_node_profile.pdf`` — \\(\\sigma_{\\mathrm{nodes},i}\\) relative to its cell average
  along the array (appendix: supports \\(\\mathrm{Var}(\\mu_{\\mathrm{nodes},i})\\approx 0\\),
  a laterally stationary field).

Held-out calibration of the hierarchical models is in ``calibration_crps_pit.py``
and ``tail_rates.py``.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    CENTER_NODE,
    FACTORS,
    METRICS,
    N_NODES,
    N_SEEDS,
    SPREAD_KINDS,
    SPREAD_REPLICATE,
    load_spread,
    spread_dir,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from config import (  # noqa: E402
    ANNOTATION_FONTSIZE,
    LABEL_FONTSIZE,
    TOL_BRIGHT,
    add_panel_label,
    apply_full_paper_style,
    factor_color,
    figsize,
    metric_color,
    metric_label,
    save_figure,
)

warnings.filterwarnings("ignore")
apply_full_paper_style(auto_format=True, frame="open", grid=False)

FACTOR_DISPLAY = {
    "Vs1": r"$V_{s1}$",
    "Height": r"$H$",
    "CoV": "CoV",
    "rH": r"$r_h$",
    "aHV": r"$a_{hv}$",
}
SPREAD_SYMBOL = {"within": r"\sigma_{\mathrm{within},j}", "between": r"\sigma_{\mathrm{nodes},i}"}
MODEL_MARK = dict(marker="D", color="0.15", ms=3.2, ls="none", zorder=4)
LOG_TICK_FMT = mticker.FuncFormatter(lambda v, _: f"{v:g}")


def fig_dir() -> Path:
    return spread_dir("figures")


def _fmt_level(v: float) -> str:
    return f"{int(v)}" if float(v).is_integer() else f"{v:g}"


def level_geomeans(df: pd.DataFrame, factor: str) -> pd.DataFrame:
    """Geometric-mean spread over the cells at each level, per replicate."""
    ok = df[np.isfinite(df["Z"])]
    return ok.groupby([factor, "replicate"])["Z"].mean().unstack(factor).apply(np.exp)


def plot_spread_by_factor(kind: str) -> None:
    cells = pd.read_csv(spread_dir(kind) / "cell_predictions.csv")
    rep = SPREAD_REPLICATE[kind]
    fig, axes = plt.subplots(
        len(METRICS), len(FACTORS), figsize=figsize(height=6.4), sharey="row", squeeze=False
    )
    for i, metric in enumerate(METRICS):
        cm = cells[cells["metric"] == metric]
        if cm.empty:
            for j in range(len(FACTORS)):
                axes[i, j].set_axis_off()
            axes[i, 0].text(
                0.0,
                0.5,
                f"{metric_label(metric)}: not modelled (frequency resolution)",
                transform=axes[i, 0].transAxes,
                fontsize=ANNOTATION_FONTSIZE,
                va="center",
            )
            continue
        df = load_spread(kind, metric)
        for j, factor in enumerate(FACTORS):
            ax = axes[i, j]
            gm = level_geomeans(df, factor)
            levels = gm.columns.to_numpy(dtype=float)
            pos = np.arange(len(levels))
            bp = ax.boxplot(
                [gm[c].dropna().to_numpy() for c in gm.columns],
                positions=pos,
                widths=0.5,
                whis=(5, 95),
                showfliers=False,
                patch_artist=True,
                medianprops=dict(color="0.2", lw=0.8),
                whiskerprops=dict(lw=0.6),
                capprops=dict(lw=0.6),
                boxprops=dict(lw=0.6),
            )
            for patch in bp["boxes"]:
                patch.set_facecolor(factor_color(factor))
                patch.set_alpha(0.45)
            model = np.exp(cm.groupby(factor)["mu"].mean().reindex(levels).to_numpy())
            ax.plot(pos, model, label=r"Model $\exp(\hat m)$" if j == 0 else None, **MODEL_MARK)
            ax.set_yscale("log")
            ax.set_xticks(pos, [_fmt_level(v) for v in levels])
            ax.set_xlim(-0.6, len(levels) - 0.4)
            if i == 0 or (i == 1 and kind == "within"):
                ax.set_title(FACTOR_DISPLAY[factor])
            if j == 0:
                ax.set_ylabel(f"{metric_label(metric)}\n${SPREAD_SYMBOL[kind]}$")
            ax.yaxis.set_major_locator(mticker.LogLocator(base=10, subs=(1.0, 2.0, 3.0, 5.0)))
            ax.yaxis.set_major_formatter(LOG_TICK_FMT)
            ax.yaxis.set_minor_locator(mticker.LogLocator(base=10, subs=np.arange(2, 10)))
            ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    n_rep = N_SEEDS if kind == "within" else N_NODES
    handles, labels = next(
        (a.get_legend_handles_labels() for a in axes.ravel() if a.get_legend_handles_labels()[0]),
        ([], []),
    )
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=2,
        frameon=False,
        fontsize=LABEL_FONTSIZE,
        bbox_to_anchor=(0.5, 1.0),
    )
    fig.tight_layout(pad=0.4, rect=(0, 0, 1, 0.97))
    fig.text(
        0.995,
        0.995,
        f"boxes: {n_rep} {rep}s (5–95%)",
        ha="right",
        va="top",
        fontsize=ANNOTATION_FONTSIZE,
        color="0.35",
    )
    save_figure(fig, f"spread_by_factor_{kind}", out_dir=fig_dir())
    plt.close(fig)


def plot_sB_node_profile() -> pd.DataFrame:
    rows = []
    fig, axes = plt.subplots(1, len(METRICS), figsize=figsize(height=1.9), sharey=True)
    for k, metric in enumerate(METRICS):
        df = load_spread("between", metric)
        rel = df["spread"] / df.groupby("cell")["spread"].transform("mean")
        q = rel.groupby(df["node"]).quantile([0.05, 0.5, 0.95]).unstack()
        ax = axes[k]
        ax.fill_between(q.index, q[0.05], q[0.95], color=metric_color(metric), alpha=0.3, lw=0)
        ax.plot(q.index, q[0.5], color=metric_color(metric), lw=0.9)
        ax.axhline(1.0, color="0.5", lw=0.5, ls="--")
        ax.axvline(CENTER_NODE, color=TOL_BRIGHT["red"], lw=0.6, ls=":")
        ax.set_title(metric_label(metric))
        ax.set_xlabel("Node")
        add_panel_label(ax, k)
        rows.append(
            {
                "metric": metric,
                "q05_min": float(q[0.05].min()),
                "q95_max": float(q[0.95].max()),
                "center_median": float(q.loc[CENTER_NODE, 0.5]),
            }
        )
    axes[0].set_ylabel(r"$\sigma_{\mathrm{nodes},i}$ / cell mean")
    fig.tight_layout(pad=0.4)
    save_figure(fig, "sB_node_profile", out_dir=fig_dir())
    plt.close(fig)
    return pd.DataFrame(rows)


def main() -> None:
    out = fig_dir()
    for kind in SPREAD_KINDS:
        plot_spread_by_factor(kind)
    prof = plot_sB_node_profile()
    prof.to_csv(out / "sB_node_profile.csv", index=False)
    lines = [
        "# Spread-model figures",
        "",
        r"- `spread_by_factor_<kind>`: box = per-replicate geometric mean of the spread over "
        "the 81 cells at each factor level (5–95% whiskers); replicates are seeds (within) or "
        r"nodes (between). Diamond = model \(\exp\) of the mean location head \(\hat m\) over those cells. "
        "f0 within-seed is not modelled.",
        r"- `sB_node_profile` (appendix): \(\sigma_{\mathrm{nodes},i}\) / its cell mean along the array; "
        "median and 5–95% band over the 243 cells. A flat profile means the across-seed "
        r"variance does not depend on position, so \(\mathrm{Var}(\mu_{\mathrm{nodes},i})\approx 0\).",
        "",
        "## Node profile of sigma_nodes,i (relative to cell mean)",
        "",
        prof.to_markdown(index=False, floatfmt=".3f"),
        "",
    ]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
