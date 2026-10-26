"""Nature SHAP beeswarm of the three hierarchical NGBoost heads (Fig15).

One 3×5 figure: rows = μ (site average), σ_between (between seeds) and
σ_within (within seed), all in units of log χ; columns = χ metrics. Each panel
has 243 points, one per design cell. Design factors have three experimental
levels, so points are coloured Low / Medium / High with a discrete legend
instead of a colour bar. The f0 σ_within panel is the observed per-cell RMS.

Reads the SHAP cache of ``shap_ngboost.py`` and writes ``shap_beeswarm.pdf``
under ``figure_dir("chi_shap", "shap_beeswarm")``.
"""

from __future__ import annotations

import json
import string
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FEATURE_DISPLAY, METRICS, NGB_FEATURES, out_dir  # noqa: E402
from heads import HEAD_LABELS, HEADS, head_available, mark_not_modelled  # noqa: E402
from shap_ngboost import cache_key, load_or_compute  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from config import (  # noqa: E402
    LABEL_FONTSIZE,
    TICK_LABELSIZE,
    apply_full_paper_style,
    figsize,
    metric_label,
    save_figure,
)

from seiskit.plot_config import get_crameri_cmap  # noqa: E402

warnings.filterwarnings("ignore")
apply_full_paper_style(auto_format=True, frame="boxed", grid=False)

BOX_SPINE_LW = 1.0
BOX_SPINE_COLOR = "0.15"
NICE_STEPS = (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 4.5, 5.0, 6.0, 8.0, 10.0)
LEVEL_LABELS = ("Low", "Medium", "High")
ROWS = tuple((h, HEAD_LABELS[h]) for h in HEADS)


def _level_codes(X: np.ndarray) -> np.ndarray:
    """Map each three-level column to {0, 1, 2} = low / medium / high."""
    out = np.empty(X.shape, dtype=np.float64)
    for j in range(X.shape[1]):
        col = np.asarray(X[:, j], dtype=float)
        uniq = np.sort(np.unique(col[np.isfinite(col)]))
        mapping = {float(v): float(i) for i, v in enumerate(uniq)}
        out[:, j] = np.fromiter((mapping[float(v)] for v in col), dtype=np.float64, count=len(col))
    return out


def _beeswarm_offsets(
    x: np.ndarray,
    *,
    rng: np.random.Generator,
    nbins: int = 40,
    max_spread: float = 0.36,
) -> np.ndarray:
    """Density-based vertical jitter (violin of dots, not uniform noise)."""
    n = len(x)
    y = np.zeros(n, dtype=float)
    finite = np.isfinite(x)
    if int(finite.sum()) < 2:
        return (rng.random(n) - 0.5) * 0.12
    xv = x[finite]
    lo, hi = np.quantile(xv, [0.002, 0.998])
    if not np.isfinite(lo) or hi <= lo:
        y[finite] = (rng.random(int(finite.sum())) - 0.5) * 0.12
        return y
    bins = np.linspace(lo, hi, nbins + 1)
    idx = np.clip(np.digitize(np.clip(x, lo, hi), bins) - 1, 0, nbins - 1)
    for b in range(nbins):
        m = finite & (idx == b)
        k = int(m.sum())
        if k <= 1:
            continue
        span = max_spread * min(1.0, 0.20 + 0.80 * (k / 24.0))
        offs = np.linspace(-span, span, k)
        rng.shuffle(offs)
        y[m] = offs
    return y


def _level_cmap() -> tuple[ListedColormap, list]:
    base = get_crameri_cmap("managua", reverse=True)
    colors = [base(0.05), base(0.50), base(0.95)]
    return ListedColormap(colors), colors


def _box_axes(ax: plt.Axes) -> None:
    """Conference-style closed frame: all four spines, dark hairline."""
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(BOX_SPINE_LW)
        spine.set_color(BOX_SPINE_COLOR)


def _nice_limit(half: float) -> float:
    """Smallest 1–2–2.5–5-style half-range that fits *half* with a little air."""
    need = max(float(half), 1e-6)
    base = 10.0 ** np.floor(np.log10(need))
    for m in NICE_STEPS:
        cand = m * base
        if cand + 1e-12 >= need:
            return float(cand)
    return float(10.0 * base)


def _beeswarm_panel(
    ax: plt.Axes,
    shap_values: np.ndarray,
    levels: np.ndarray,
    *,
    order: np.ndarray,
    cmap: ListedColormap,
    x_lim: tuple[float, float],
    rng: np.random.Generator,
) -> str:
    """Draw one panel; return the emptier top corner (``"left"`` / ``"right"``)."""
    n_feat = len(order)
    for row, j in enumerate(order):
        vals = shap_values[:, j]
        ax.scatter(
            vals,
            row + _beeswarm_offsets(vals, rng=rng),
            c=levels[:, j],
            cmap=cmap,
            vmin=0.0,
            vmax=2.0,
            s=4.0,
            alpha=0.7,
            linewidths=0,
            rasterized=True,
            zorder=0,
            clip_on=True,
        )
    ax.axvline(0.0, color="0.55", lw=0.5, ls="--", zorder=1)
    ax.set_yticks(range(n_feat))
    ax.set_yticklabels([FEATURE_DISPLAY.get(NGB_FEATURES[j], NGB_FEATURES[j]) for j in order])
    ax.set_ylim(-0.5, n_feat - 0.2)
    lo, hi = x_lim
    ax.set_xlim(lo, hi)
    ax.set_xticks([lo, 0.0, hi])
    labels = ax.set_xticklabels([f"{t:g}" for t in (lo, 0.0, hi)])
    # end labels inward so neighbouring columns do not collide
    labels[0].set_horizontalalignment("left")
    labels[-1].set_horizontalalignment("right")
    ax.tick_params(labelsize=TICK_LABELSIZE, length=2.0, width=0.6, direction="out")
    ax.tick_params("y", length=0)
    ax.tick_params(top=False, right=False)
    ax.set_rasterization_zorder(1)
    _box_axes(ax)
    top = shap_values[:, order[-1]]
    return "left" if np.sum(top > 0.3 * hi) > np.sum(top < 0.3 * lo) else "right"


def _panel_letter(ax: plt.Axes, index: int, side: str) -> None:
    """Panel letter in the top corner that the top-row swarm leaves free."""
    ax.text(
        0.035 if side == "left" else 0.965,
        0.97,
        f"({string.ascii_lowercase[index % 26]})",
        transform=ax.transAxes,
        ha=side,
        va="top",
        fontsize=8,
        fontweight="bold",
        fontfamily="sans-serif",
        bbox={
            "boxstyle": "round,pad=0.15",
            "facecolor": "white",
            "edgecolor": "none",
            "alpha": 0.75,
        },
        zorder=10,
    )


def _feature_order(store: dict[str, np.ndarray]) -> np.ndarray:
    """Shared y-order: most important overall at the top of every panel."""
    acc = np.zeros(len(NGB_FEATURES), dtype=float)
    for sv in store.values():
        per = np.mean(np.abs(sv), axis=0)
        acc += per / (float(per.sum()) or 1.0)
    return np.argsort(acc / max(len(store), 1))


def plot_beeswarm(
    store: dict[str, np.ndarray],
    X: np.ndarray,
    *,
    out: Path,
    rows=ROWS,
    legend_title: str = "Design factor level",
    stem: str = "shap_beeswarm",
    key_fn=cache_key,
    available=head_available,
) -> dict:
    """len(rows) × metrics beeswarm; missing (row, metric) panels are marked not modelled."""
    cmap, level_colors = _level_cmap()
    levels = _level_codes(X)
    order = _feature_order(store)
    rng = np.random.default_rng(0)

    n_rows, n_metrics = len(rows), len(METRICS)
    # legend strip (one line, plus the column titles below it) and bottom margin
    # in inches so 2- and 3-row layouts both fit
    panels_h, legend_h, bottom_h = 1.70 * n_rows, 0.44, 0.33
    fig_h = panels_h + legend_h + bottom_h
    fig = plt.figure(figsize=figsize(height=fig_h))
    gs = fig.add_gridspec(
        2,
        1,
        height_ratios=[legend_h, panels_h],
        hspace=0.0,
        top=0.995,
        bottom=bottom_h / fig_h,
        left=0.105,
        right=0.992,
    )
    ax_leg = fig.add_subplot(gs[0])
    ax_leg.set_axis_off()
    gs_plots = gs[1].subgridspec(n_rows, n_metrics, hspace=0.19, wspace=0.09)
    axes = np.array(
        [[fig.add_subplot(gs_plots[r, c]) for c in range(n_metrics)] for r in range(n_rows)]
    )
    xlims = {}
    for row, (key, row_title) in enumerate(rows):
        label_col = 0
        for col, metric in enumerate(METRICS):
            ax = axes[row, col]
            if row == 0:
                ax.set_title(metric_label(metric, log=True), fontsize=LABEL_FONTSIZE, pad=3)
            if col == 0:
                ax.set_ylabel(row_title, fontsize=LABEL_FONTSIZE, labelpad=2)
            if not available(key, metric):
                _panel_letter(ax, row * n_metrics + col, "right")
                mark_not_modelled(ax)
                if col == label_col:
                    ax.set_yticks(range(len(order)))
                    ax.set_yticklabels(
                        [FEATURE_DISPLAY.get(NGB_FEATURES[j], NGB_FEATURES[j]) for j in order]
                    )
                    ax.set_ylim(-0.5, len(order) - 0.2)
                    ax.tick_params(axis="y", labelleft=True, length=0, labelsize=TICK_LABELSIZE)
                _box_axes(ax)
                continue
            sv = store[key_fn(key, metric)]
            L = _nice_limit(float(np.max(np.abs(sv))))
            xlims[f"{key}|{metric}"] = [-L, L]
            side = _beeswarm_panel(ax, sv, levels, order=order, cmap=cmap, x_lim=(-L, L), rng=rng)
            _panel_letter(ax, row * n_metrics + col, side)
            ax.set_xlabel(
                "SHAP value" if (row == n_rows - 1 and col == n_metrics // 2) else "",
                fontsize=LABEL_FONTSIZE,
                labelpad=2,
            )
            if col != label_col:
                ax.tick_params(axis="y", left=False, labelleft=False, length=0)

    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=c,
            markeredgecolor="none",
            markersize=6,
            label=lab,
        )
        for c, lab in zip(level_colors, LEVEL_LABELS)
    ]
    # title inline as a marker-less first entry, so the legend is one line
    handles.insert(0, Line2D([0], [0], ls="none", marker="none", label=f"{legend_title}:"))
    ax_leg.legend(
        handles=handles,
        loc="upper center",
        ncol=len(handles),
        fontsize=LABEL_FONTSIZE,
        frameon=False,
        columnspacing=0.8,
        handletextpad=0.25,
        borderpad=0.0,
        handlelength=0.9,
    )
    save_figure(fig, stem, out_dir=out)
    plt.close(fig)
    return xlims


def main() -> None:
    out = out_dir("shap_beeswarm")
    store, X = load_or_compute()
    xlims = plot_beeswarm(store, X, out=out)
    meta = {
        "explain": "243-cell design grid (background = same grid)",
        "shap": "exact interventional (shap_ngboost.py)",
        "layout": "3 rows (mu, sigma_between, sigma_within) x 5 metrics",
        "xlims": xlims,
    }
    (out / "shap_beeswarm_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    lines = [
        "# SHAP beeswarm — three hierarchical heads (Fig15)",
        "",
        r"- Row 1: \(\mu\), location head of the seed-mean model (site average).",
        r"- Row 2: \(\sigma_{\mathrm{between}}\), scale head of the seed-mean model (between seeds).",
        r"- Row 3: \(\sigma_{\mathrm{within}}=\exp(m+v^2)\), RMS within-seed SD from the "
        r"\(\log\sigma_{\mathrm{within},j}\) model. f0: observed per-cell RMS, since the Normal on its "
        r"bimodal \(\log\sigma_{\mathrm{within},j}\) overstates the second moment.",
        r"- All three rows are in units of \(\log\chi\) (natural log).",
        r"- Columns: \(f_0^N\), \(|TF|_0^N\), \(\mathrm{PGA}^N\), \(\mathrm{SA}^N\), \(I_a^N\).",
        "- 243 points per panel (one per design cell); colour = factor level.",
        "- Shared y-order; symmetric x-limits per panel.",
        "",
    ]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
