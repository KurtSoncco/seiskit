"""Violin grids of χ ratios across design-factor levels (Fig9).

Two Nature-width figures under ``figure_dir("chi_variables", "factor_violins")``
(rows all five metrics; cols design factors):

- ``chi_violins_one_seed_all_nodes.pdf`` — representative seed, all nodes (within-seed)
- ``chi_violins_center_node_all_seeds.pdf`` — center node, all seeds (between-seed)

Each panel: observations of that sample at that factor level (marginal over
other factors), violin shape from a fixed subsample, P5 / median / P95 from
the full finite sample connected across levels.

Display labels use SA (not PSA) for the site-period spectral ordinate column
``PSA_ratio`` in ``join_master.h5``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import PolyCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _shared import SAMPLE_LABELS, SAMPLES, Sample, select_sample  # noqa: E402
from config import (  # noqa: E402
    BOX_ROOT,
    DATA_LINEWIDTH,
    FACTORS,
    LABEL_FONTSIZE,
    METRICS,
    add_panel_label,
    apply_full_paper_style,
    figsize,
    figure_dir,
    metric_color,
    metric_label,
    save_figure,
)

apply_full_paper_style(auto_format=True, frame="open", grid=False)

DATA_PATH = BOX_ROOT / "peak_analysis" / "join_master.h5"

VIOLIN_N = 8_000
RNG = np.random.default_rng(42)
VIOLIN_ALPHA = 0.60
LINE_ALPHA = 0.95
LOG_Y_METRICS = frozenset({"abs_TF_ratio", "Ia_ratio"})
GRID_ALPHA = 0.5

PCT_STYLES = {
    "median": {"ls": "-", "marker": "o", "label": "Median"},
    "p5": {"ls": "--", "marker": "s", "label": "$P_{5}$"},
    "p95": {"ls": ":", "marker": "D", "label": "$P_{95}$"},
}

Y_LIMS = {
    "f_ratio": (0.4, 2.0),
    "abs_TF_ratio": (1e-2, 1e1),
    "PGA_ratio": (0.0, 2.5),
    "PSA_ratio": (0.0, 2.5),
    "Ia_ratio": (1e-2, 1e1),
}

Y_LIMS_CENTERED = {
    "f_ratio": (0.7, 1.3),
    "abs_TF_ratio": (1e-2, 1e1),
    "PGA_ratio": (0.2, 1.8),
    "PSA_ratio": (0.2, 1.8),
    "Ia_ratio": (5e-2, 3e0),
}

FACTOR_XLABELS = {
    "Vs1": r"$V_{s1}$ (m/s)",
    "Height": r"$H$ (m)",
    "CoV": "CoV",
    "rH": r"$r_h$ (m)",
    "aHV": r"$a_{hv}$",
}

SPLIT_WIDTH = 0.65
# Left half uses the row's metric color; right half uses contrasting charcoal
RIGHT_COLOR = "0.18"
LEFT_VIOLIN_ALPHA = 0.55
RIGHT_VIOLIN_ALPHA = 0.20
SPLIT_DODGE = 0.08
LEFT_MARKER = "o"
RIGHT_MARKER = "^"
MARKER_SIZE = 2.6
RAW_MARKER_SIZE = 3.2


def load_ratios(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load joined ratio table; rename channel → node."""
    cols = [
        "Vs1",
        "Height",
        "CoV",
        "rH",
        "aHV",
        "channel",
        "seed",
        *METRICS,
    ]
    with h5py.File(path, "r") as f:
        g = f["master"]
        df = pd.DataFrame({c: g[c][:] for c in cols})
    return df.rename(columns={"channel": "node"})


def _format_level(value: float) -> str:
    if float(value).is_integer():
        return f"{int(value)}"
    return f"{value:g}"


def _finite_positive(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return x[np.isfinite(x) & (x > 0)]


def _subsample(x: np.ndarray, n_max: int = VIOLIN_N) -> np.ndarray:
    if x.size <= n_max:
        return x
    idx = RNG.choice(x.size, size=n_max, replace=False)
    return x[idx]


def level_stats(
    df: pd.DataFrame,
    metric: str,
    factor: str,
) -> tuple[list[float], list[np.ndarray], list[tuple[float, float, float]]]:
    """Return (levels, violin_samples, (p5, med, p95) per level)."""
    levels = sorted(df[factor].unique())
    samples: list[np.ndarray] = []
    pcts: list[tuple[float, float, float]] = []
    for lv in levels:
        full = _finite_positive(df.loc[df[factor] == lv, metric].to_numpy())
        if full.size == 0:
            samples.append(np.array([np.nan]))
            pcts.append((np.nan, np.nan, np.nan))
            continue
        p5, med, p95 = np.percentile(full, [5, 50, 95])
        samples.append(_subsample(full))
        pcts.append((float(p5), float(med), float(p95)))
    return [float(lv) for lv in levels], samples, pcts


def _style_violins(parts: dict, color: str) -> None:
    bodies = parts.get("bodies", [])
    for body in bodies:
        if isinstance(body, PolyCollection):
            body.set_facecolor(color)
            body.set_edgecolor(color)
            body.set_alpha(VIOLIN_ALPHA)
            body.set_linewidth(0.6)


def _violin_width(levels: list[float]) -> float:
    """Width in data units ≈ 35% of the smallest adjacent gap."""
    arr = np.asarray(levels, dtype=float)
    if arr.size < 2:
        return 0.4 * abs(arr[0]) if arr.size else 1.0
    return 0.35 * float(np.min(np.diff(arr)))


def draw_panel(
    ax: plt.Axes,
    df: pd.DataFrame,
    metric: str,
    factor: str,
    *,
    log_y: bool,
) -> None:
    color = metric_color(metric)
    levels, samples, pcts = level_stats(df, metric, factor)
    positions = np.asarray(levels, dtype=float)
    width = _violin_width(levels)

    plot_data = [s for s in samples if s.size and np.isfinite(s).any()]
    plot_pos = [p for s, p in zip(samples, positions) if s.size and np.isfinite(s).any()]
    if plot_data:
        parts = ax.violinplot(
            plot_data,
            positions=plot_pos,
            showmeans=False,
            showmedians=False,
            showextrema=False,
            widths=width,
        )
        _style_violins(parts, color)

    p5s = [t[0] for t in pcts]
    meds = [t[1] for t in pcts]
    p95s = [t[2] for t in pcts]
    kw = dict(color=color, linewidth=DATA_LINEWIDTH, alpha=LINE_ALPHA, zorder=5)
    ax.plot(positions, meds, PCT_STYLES["median"]["ls"], **kw)
    ax.plot(positions, p5s, PCT_STYLES["p5"]["ls"], **kw)
    ax.plot(positions, p95s, PCT_STYLES["p95"]["ls"], **kw)

    ax.set_xticks(positions)
    ax.set_xticklabels([_format_level(lv) for lv in levels])
    pad = 0.6 * width
    ax.set_xlim(positions[0] - pad, positions[-1] + pad)
    ax.set_ylim(*Y_LIMS[metric])
    if log_y:
        ax.set_yscale("log")

    ax.grid(True, which="major", alpha=GRID_ALPHA, linewidth=0.4)
    ax.set_axisbelow(True)


def make_figure(df: pd.DataFrame, *, sample: Sample, out_dir: Path) -> list[Path]:
    df = select_sample(df, sample)
    metrics = tuple(METRICS)
    nrows, ncols = len(metrics), len(FACTORS)
    # 5×5 grid: stay under journal max height (~6.69 in)
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=figsize(height=6.5),
        sharex="col",
        sharey="row",
        constrained_layout=False,
    )

    fig.subplots_adjust(
        left=0.09,
        right=0.98,
        bottom=0.06,
        top=0.92,
        wspace=0.10,
        hspace=0.16,
    )

    panel_i = 0
    for r, metric in enumerate(metrics):
        log_y = metric in LOG_Y_METRICS
        for c, factor in enumerate(FACTORS):
            ax = axes[r, c]
            draw_panel(ax, df, metric, factor, log_y=log_y)
            add_panel_label(ax, panel_i)
            panel_i += 1

            if c == 0:
                ax.set_ylabel(metric_label(metric), fontsize=LABEL_FONTSIZE)
                ax.yaxis.set_label_coords(-0.32, 0.5)
            else:
                ax.tick_params(labelleft=False)

            if r == nrows - 1:
                ax.set_xlabel(FACTOR_XLABELS[factor], fontsize=LABEL_FONTSIZE)
            else:
                ax.tick_params(labelbottom=False)

    fig.align_ylabels(axes[:, 0])

    handles = [
        Line2D(
            [0],
            [0],
            color="0.2",
            ls=PCT_STYLES[k]["ls"],
            lw=DATA_LINEWIDTH,
            label=PCT_STYLES[k]["label"],
        )
        for k in ("median", "p5", "p95")
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=3,
        frameon=False,
        fontsize=LABEL_FONTSIZE,
        bbox_to_anchor=(0.5, 0.995),
        title=SAMPLE_LABELS[sample],
        title_fontsize=LABEL_FONTSIZE,
    )

    return save_figure(fig, f"chi_violins_{sample}", out_dir=out_dir)


def _style_split_half(
    parts: dict,
    color: str,
    *,
    alpha: float,
    edgecolor: str | None = None,
    hatch: str = "",
) -> None:
    bodies = parts.get("bodies", [])
    for body in bodies:
        if isinstance(body, PolyCollection):
            body.set_facecolor(color)
            body.set_edgecolor(edgecolor or color)
            body.set_alpha(alpha)
            body.set_linewidth(0.6)
            if hatch:
                body.set_hatch(hatch)


def _draw_split_panel(
    ax: plt.Axes,
    levels: list[float],
    left_samples: list[np.ndarray],
    left_pcts: list[tuple[float, float, float]],
    right_samples: list[np.ndarray],
    right_pcts: list[tuple[float, float, float]],
    metric: str,
    *,
    log_y: bool,
    ylims: dict[str, tuple[float, float]],
    unity_line: bool = False,
    connect_lines: bool = True,
) -> None:
    color = metric_color(metric)
    positions = np.arange(len(levels), dtype=float)

    l_data = [s for s in left_samples if s.size and np.isfinite(s).any()]
    l_pos = [p for s, p in zip(left_samples, positions) if s.size and np.isfinite(s).any()]
    if l_data:
        parts_l = ax.violinplot(
            l_data,
            positions=l_pos,
            showmeans=False,
            showmedians=False,
            showextrema=False,
            widths=SPLIT_WIDTH,
            side="low",
        )
        _style_split_half(parts_l, color, alpha=LEFT_VIOLIN_ALPHA)

    r_data = [s for s in right_samples if s.size and np.isfinite(s).any()]
    r_pos = [p for s, p in zip(right_samples, positions) if s.size and np.isfinite(s).any()]
    if r_data:
        parts_r = ax.violinplot(
            r_data,
            positions=r_pos,
            showmeans=False,
            showmedians=False,
            showextrema=False,
            widths=SPLIT_WIDTH,
            side="high",
        )
        _style_split_half(
            parts_r,
            color,
            alpha=RIGHT_VIOLIN_ALPHA,
            edgecolor=RIGHT_COLOR,
            hatch="///",
        )

    x_left = positions - SPLIT_DODGE
    x_right = positions + SPLIT_DODGE
    if connect_lines:
        kw_l = dict(
            color=color,
            marker=LEFT_MARKER,
            ms=MARKER_SIZE,
            markerfacecolor="white",
            markeredgewidth=0.75,
            linewidth=DATA_LINEWIDTH,
            alpha=LINE_ALPHA,
            zorder=5,
        )
        kw_r = dict(
            color=RIGHT_COLOR,
            marker=RIGHT_MARKER,
            ms=MARKER_SIZE,
            markerfacecolor="white",
            markeredgewidth=0.75,
            linewidth=DATA_LINEWIDTH,
            alpha=LINE_ALPHA,
            zorder=6,
        )
        for idx, key in enumerate(("p5", "median", "p95")):
            ls = PCT_STYLES[key]["ls"]
            ax.plot(x_left, [t[idx] for t in left_pcts], ls, **kw_l)
            ax.plot(x_right, [t[idx] for t in right_pcts], ls, **kw_r)
    else:
        for idx, key in enumerate(("p5", "median", "p95")):
            mk = PCT_STYLES[key]["marker"]
            # Left (center node, all seeds): filled symbols
            ax.plot(
                x_left,
                [t[idx] for t in left_pcts],
                ls="none",
                marker=mk,
                ms=RAW_MARKER_SIZE,
                markerfacecolor=color,
                markeredgecolor="0.15",
                markeredgewidth=0.65,
                alpha=LINE_ALPHA,
                zorder=5,
            )
            # Right (one seed, all nodes): white-filled (hollow) symbols
            ax.plot(
                x_right,
                [t[idx] for t in right_pcts],
                ls="none",
                marker=mk,
                ms=RAW_MARKER_SIZE,
                markerfacecolor="white",
                markeredgecolor=RIGHT_COLOR,
                markeredgewidth=0.8,
                alpha=LINE_ALPHA,
                zorder=6,
            )

    if unity_line:
        ax.axhline(1.0, color="0.35", ls="--", lw=0.6, zorder=1)

    ax.set_xticks(positions)
    ax.set_xticklabels([_format_level(lv) for lv in levels])
    ax.set_xlim(-0.48, len(levels) - 0.52)
    ax.set_ylim(*ylims[metric])
    if log_y:
        ax.set_yscale("log")

    ax.grid(True, which="major", alpha=GRID_ALPHA, linewidth=0.4)
    ax.set_axisbelow(True)


def _split_legend(
    fig: plt.Figure,
    left_label: str,
    right_label: str,
    *,
    connect_lines: bool = True,
) -> None:
    if connect_lines:
        handles = [
            Line2D(
                [0],
                [0],
                color=metric_color("abs_TF_ratio"),
                marker=LEFT_MARKER,
                ms=MARKER_SIZE + 0.8,
                markerfacecolor="white",
                markeredgewidth=0.8,
                ls="-",
                lw=DATA_LINEWIDTH,
                label=f"Left (metric color, ○): {left_label}",
            ),
            Line2D(
                [0],
                [0],
                color=RIGHT_COLOR,
                marker=RIGHT_MARKER,
                ms=MARKER_SIZE + 0.8,
                markerfacecolor="white",
                markeredgewidth=0.8,
                ls="-",
                lw=DATA_LINEWIDTH,
                label=f"Right (hatched, △): {right_label}",
            ),
            *[
                Line2D(
                    [0],
                    [0],
                    color="0.25",
                    ls=PCT_STYLES[k]["ls"],
                    lw=DATA_LINEWIDTH,
                    label=PCT_STYLES[k]["label"],
                )
                for k in ("median", "p5", "p95")
            ],
        ]
    else:
        handles = [
            Patch(
                facecolor=metric_color("abs_TF_ratio"),
                edgecolor="0.25",
                alpha=LEFT_VIOLIN_ALPHA,
                label=f"{left_label} (filled)",
            ),
            Patch(
                facecolor="white",
                edgecolor=RIGHT_COLOR,
                hatch="///",
                label=f"{right_label} (open)",
            ),
            *[
                Line2D(
                    [0],
                    [0],
                    ls="none",
                    marker=PCT_STYLES[k]["marker"],
                    ms=RAW_MARKER_SIZE + 0.8,
                    markerfacecolor="0.35",
                    markeredgecolor="0.15",
                    markeredgewidth=0.7,
                    label=PCT_STYLES[k]["label"],
                )
                for k in ("median", "p5", "p95")
            ],
        ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=len(handles) if not connect_lines else 3,
        frameon=False,
        fontsize=LABEL_FONTSIZE - 0.5,
        bbox_to_anchor=(0.52, 0.992 if not connect_lines else 0.998),
        columnspacing=1.2,
        handlelength=1.4 if not connect_lines else 1.8,
    )


def make_split_raw_figure(df: pd.DataFrame, *, out_dir: Path) -> list[Path]:
    """Option 1: Split violins of raw center_node_all_seeds (left) vs one_seed_all_nodes (right)."""
    df_between = select_sample(df, "center_node_all_seeds")
    df_within = select_sample(df, "one_seed_all_nodes")
    metrics = tuple(METRICS)
    nrows, ncols = len(metrics), len(FACTORS)
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=figsize(height=6.5),
        sharex="col",
        sharey="row",
        constrained_layout=False,
    )
    fig.subplots_adjust(left=0.105, right=0.985, bottom=0.06, top=0.90, wspace=0.10, hspace=0.16)

    panel_i = 0
    for r, metric in enumerate(metrics):
        log_y = metric in LOG_Y_METRICS
        for c, factor in enumerate(FACTORS):
            ax = axes[r, c]
            levels, samp_b, pct_b = level_stats(df_between, metric, factor)
            _, samp_w, pct_w = level_stats(df_within, metric, factor)
            _draw_split_panel(
                ax,
                levels,
                samp_b,
                pct_b,
                samp_w,
                pct_w,
                metric,
                log_y=log_y,
                ylims=Y_LIMS,
                connect_lines=False,
            )
            add_panel_label(ax, panel_i)
            panel_i += 1
            if c == 0:
                ax.set_ylabel(metric_label(metric), fontsize=LABEL_FONTSIZE)
                ax.yaxis.set_label_coords(-0.32, 0.5)
            else:
                ax.tick_params(labelleft=False)
            if r == nrows - 1:
                ax.set_xlabel(FACTOR_XLABELS[factor], fontsize=LABEL_FONTSIZE)
            else:
                ax.tick_params(labelbottom=False)

    fig.align_ylabels(axes[:, 0])

    _split_legend(
        fig,
        "Center node, all seeds",
        "One seed, all nodes",
        connect_lines=False,
    )
    return save_figure(fig, "chi_violins_split_raw", out_dir=out_dir)


def _centered_level_stats(
    log_df: pd.DataFrame,
    cell_mu: pd.DataFrame,
    seed_mu: pd.DataFrame,
    metric: str,
    factor: str,
) -> tuple[
    list[float],
    list[np.ndarray],
    list[tuple[float, float, float]],
    list[np.ndarray],
    list[tuple[float, float, float]],
]:
    """Return (levels, between_samples, between_pcts, within_samples, within_pcts) aligned to level geomean."""
    levels = sorted(log_df[factor].unique())
    b_samples: list[np.ndarray] = []
    b_pcts: list[tuple[float, float, float]] = []
    w_samples: list[np.ndarray] = []
    w_pcts: list[tuple[float, float, float]] = []

    is_center_node = log_df["node"] == 50
    for lv in levels:
        mask = log_df[factor] == lv
        lvl_mu = float(log_df.loc[mask, metric].mean())
        # Between-seed: 1 row per (cell, seed) using center node row to avoid 101x duplication
        b_mask = mask & is_center_node
        b_vals = np.exp(lvl_mu + (seed_mu.loc[b_mask, metric] - cell_mu.loc[b_mask, metric]).to_numpy())
        b_vals = _finite_positive(b_vals)
        # Within-seed: node deviations around each seed's spatial log-mean
        w_vals = np.exp(lvl_mu + (log_df.loc[mask, metric] - seed_mu.loc[mask, metric]).to_numpy())
        w_vals = _finite_positive(w_vals)

        for vals, s_list, p_list in ((b_vals, b_samples, b_pcts), (w_vals, w_samples, w_pcts)):
            if vals.size == 0:
                s_list.append(np.array([np.nan]))
                p_list.append((np.nan, np.nan, np.nan))
            else:
                p5, med, p95 = np.percentile(vals, [5, 50, 95])
                s_list.append(_subsample(vals))
                p_list.append((float(p5), float(med), float(p95)))

    return [float(lv) for lv in levels], b_samples, b_pcts, w_samples, w_pcts


def make_split_centered_figure(df: pd.DataFrame, *, out_dir: Path) -> list[Path]:
    """Option 2: Cell-centered split violins (left = between-seed, right = within-seed)."""
    log_df = df.copy()
    for m in METRICS:
        v = log_df[m].to_numpy(dtype=float)
        ok = np.isfinite(v) & (v > 0)
        log_df[m] = np.where(ok, np.log(np.where(ok, v, 1.0)), np.nan)

    cell_mu = log_df.groupby(list(FACTORS))[list(METRICS)].transform("mean")
    seed_mu = log_df.groupby([*FACTORS, "seed"])[list(METRICS)].transform("mean")

    metrics = tuple(METRICS)
    nrows, ncols = len(metrics), len(FACTORS)
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=figsize(height=6.5),
        sharex="col",
        sharey="row",
        constrained_layout=False,
    )
    fig.subplots_adjust(left=0.105, right=0.985, bottom=0.06, top=0.90, wspace=0.10, hspace=0.16)

    panel_i = 0
    for r, metric in enumerate(metrics):
        log_y = metric in LOG_Y_METRICS
        for c, factor in enumerate(FACTORS):
            ax = axes[r, c]
            levels, samp_b, pct_b, samp_w, pct_w = _centered_level_stats(
                log_df, cell_mu, seed_mu, metric, factor
            )
            _draw_split_panel(
                ax,
                levels,
                samp_b,
                pct_b,
                samp_w,
                pct_w,
                metric,
                log_y=log_y,
                ylims=Y_LIMS_CENTERED,
                unity_line=True,
            )
            add_panel_label(ax, panel_i)
            panel_i += 1
            if c == 0:
                ax.set_ylabel(metric_label(metric), fontsize=LABEL_FONTSIZE)
                ax.yaxis.set_label_coords(-0.32, 0.5)
            else:
                ax.tick_params(labelleft=False)
            if r == nrows - 1:
                ax.set_xlabel(FACTOR_XLABELS[factor], fontsize=LABEL_FONTSIZE)
            else:
                ax.tick_params(labelbottom=False)

    fig.align_ylabels(axes[:, 0])

    _split_legend(
        fig,
        r"between-seed $\exp(\bar\mu_\ell + \mu_{\mathrm{seeds},j} - \mu)$",
        r"within-seed $\exp(\bar\mu_\ell + \log\chi_{ij} - \mu_{\mathrm{seeds},j})$",
    )
    return save_figure(fig, "chi_violins_split_centered", out_dir=out_dir)


def main() -> None:
    out_dir = figure_dir("chi_variables", "factor_violins")
    print(f"Loading {DATA_PATH} …")
    df = load_ratios()
    print(f"  rows={len(df):,}")

    for sample in SAMPLES:
        print(f"Writing violin figure [{sample}] …")
        make_figure(df, sample=sample, out_dir=out_dir)
        plt.close("all")

    print("Writing split violin figure [raw] …")
    make_split_raw_figure(df, out_dir=out_dir)
    plt.close("all")

    print("Writing split violin figure [centered] …")
    make_split_centered_figure(df, out_dir=out_dir)
    plt.close("all")


if __name__ == "__main__":
    main()
