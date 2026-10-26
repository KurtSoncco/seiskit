r"""Central measures of χ versus site frequency: seed means and node means.

One Nature-width figure: rows are the two central measures, columns the five χ
metrics, x the calculated quarter-wave frequency
\(f_{0,\mathrm{calc}}=V_{s1}/(4H)\) over all nine (H, Vs1) cases.

- top — seed means \(\mu_{\mathrm{seeds},j}\): mean of \(\log\chi\) over the nodes of seed j
- bottom — node means \(\mu_{\mathrm{nodes},i}\): mean of \(\log\chi\) over the seeds at node i

Each panel summarises the 27 (r_h, CoV, a_hv) cells of each (H, Vs1) case, so the
three elements separate the sources of variation:

- black line: geomean over the 27 cells — the (H, Vs1) effect through V_s1/4H
- shaded band: range of the 27 cell geomeans — the (r_h, CoV, a_hv) effect
- vertical bar: P10–P90 of the seed (node) geomeans, each centred on its own cell
  mean and shifted to the line, \(\exp(\bar\mu + \mu_{\cdot,k} - \mu)\) — pure
  seed-geomean (node-geomean) scatter, free of the factor effects in the band

Y-limits are shared down each metric column (both rows on one scale) and set
per metric, so f0 is not flattened by the wide |TF| range.

A second figure, ``central_f0_samples_factors.pdf``, splits the band by parameter:
rows are the metrics and columns are CoV, r_h and a_hv. The nine (H, Vs1)
frequency cases are ordered by V_s1/4H and placed at evenly spaced categorical
positions so the close 1.67 and 1.80 Hz cases remain visually distinct. The three
factor levels use high-contrast colours, markers and small horizontal offsets.
Each glyph is

- marker: geomean over the 9 cells at that level of the (H, Vs1) case
- whisker: P10–P90 of the aligned seed geomeans (seed-geomean scatter)
- box: P10–P90 of the aligned node geomeans (node-geomean scatter)

Two variants add the within-seed scatter, P10–P90 of \(\chi_{ij}/\exp(\mu_{\mathrm{seeds},j})\)
about the level geomean (the node-geomean scatter is part of it):

- ``…_factors_layers.pdf`` — lowest and highest levels only, with a shaded within-seed
  bar behind the seed-geomean whisker and node-geomean box
- ``…_factors_within.pdf`` — all levels, whisker = within-seed, box = node geomean

Writes ``central_f0_samples.pdf``, the three ``central_f0_samples_factors*.pdf`` and
``summary.md`` under ``figure_dir("chi_variables", "central_f0_samples")``.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import cast

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import (  # noqa: E402
    BOX_ROOT,
    DATA_LINEWIDTH,
    LABEL_FONTSIZE,
    METRICS,
    TICK_LABELSIZE,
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
CELL_KEYS = ["Height", "Vs1", "rH", "CoV", "aHV"]
# Row key = the column a central measure is indexed by; the mean runs over the other.
ROW_ORDER = ("seed", "node")
ROW_LABELS = {"seed": "Seed means", "node": "Node means"}
ROW_SYMBOLS = {"seed": r"$\mu_{\mathrm{seeds}}$", "node": r"$\mu_{\mathrm{nodes}}$"}
# Right-hand row strip: says what each bar's cloud is, so the legend stays generic.
ROW_STRIPS = {
    "seed": "Seed geomeans\n" + r"$\exp(\mu_{\mathrm{seeds}})$",
    "node": "Node geomeans\n" + r"$\exp(\mu_{\mathrm{nodes}})$",
}

PCT = (10, 90)
BAND_ALPHA = 0.16
BAR_LW = 1.5
MARKER_SIZE = 1.8
UNITY_COLOR = "0.3"
GRID_ALPHA = 0.18
# (bottom, top) padding as a fraction of the ln range; top leaves room for the panel letter.
Y_PAD = (0.08, 0.24)
# Labelled y-ticks: wide ranges use 1-2-5 decades, ranges under a factor of 2
# (f0) use the fine set so the axis is not left with a single "1".
WIDE_YTICKS = (0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0)
NARROW_YTICKS = (0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2)
# Per-metric overrides where the 1-2-5 set is too dense (log axis: no 0).
METRIC_YTICKS = {"abs_TF_ratio": (0.1, 0.5, 1.0)}
# Octave ticks, equally spaced on the log axis; the nine cases span 0.25–6 Hz.
# Labels every second octave: 0.25 and 0.5 collide at this panel width.
XTICKS = (0.25, 1.0, 4.0)
XTICKS_MINOR = (0.5, 2.0)
X_LIM = (0.21, 7.3)

FIG_WIDTH, FIG_HEIGHT = figsize(height=4.3)

# Factor figure: one column per random-field parameter; (H, Vs1) stay on the x axis.
COLUMN_FACTORS = {"CoV": "CoV", "rH": r"$r_h$ (m)", "aHV": r"$a_{hv}$"}
# Okabe–Ito encoding for the three factor levels (transfer-function panels use Tol Bright).
# Colour is reinforced by line style and marker shape.
LEVEL_COLORS = ("#D55E00", "#009E73", "#CC79A7")
LEVEL_LINESTYLES = (
    (0, (5.0, 2.0)),
    (0, (1.0, 1.3)),
    (0, (7.0, 2.0, 2.0, 2.0)),
)
LEVEL_MARKERS = ("o", "s", "^")
# Horizontal offsets around each evenly spaced frequency-case position.
LEVEL_DODGE = 0.20
WHISKER_LW = 0.7
WHISKER_CAP = 0.055
BOX_LW = 3.2
# Geomean marker is level-coloured with a dark edge.
GM_TICK_SIZE = 2.4
FACTOR_YTICKS = {
    "f_ratio": (0.9, 1.0),
    "abs_TF_ratio": (0.1, 1.0),
    "PGA_ratio": (0.5, 1.0),
    "PSA_ratio": (0.5, 1.0),
    "Ia_ratio": (0.1, 1.0),
}
FACTOR_FIG_SIZE = (8.4, 6.8)
# Two-level figures leave room for the wider within-seed bar.
LAYER_DODGE = 0.16
WITHIN_BAR_LW = 4.5
WITHIN_BAR_ALPHA = 0.3
SPREAD_LABELS = {
    "seed": "variation among seed spatial averages",
    "node": "variation among seed-averaged nodes",
    "within": "variation among nodes within a seed",
}
ROLE_LABELS = {"whisker": "Thin whisker", "box": "Thick bar", "bar": "Shaded bar"}
# stem: (whisker, box, bar, level indices shown)
FACTOR_FIGURES: dict[str, tuple[str, str, str | None, tuple[int, ...]]] = {
    "central_f0_samples_factors": ("seed", "node", None, (0, 1, 2)),
    "central_f0_samples_factors_layers": ("seed", "node", "within", (0, 2)),
    "central_f0_samples_factors_within": ("within", "node", None, (0, 1, 2)),
}


def load_log_ratios(path: Path = DATA_PATH) -> pd.DataFrame:
    """join_master rows with each metric as ln χ (NaN where χ ≤ 0 or missing)."""
    cols = [*CELL_KEYS, "channel", "seed", *METRICS]
    with h5py.File(path, "r") as f:
        g = cast(h5py.Group, f["master"])
        df = pd.DataFrame({c: np.asarray(cast(h5py.Dataset, g[c])[()]) for c in cols})
    df = df.rename(columns={"channel": "node"})
    for m in METRICS:
        v = df[m].to_numpy(dtype=float)
        ok = np.isfinite(v) & (v > 0)
        df[m] = np.where(ok, np.log(np.where(ok, v, 1.0)), np.nan)
    df["f0"] = df["Vs1"] / (4.0 * df["Height"])
    return df


def central_measures(df: pd.DataFrame, by: str) -> pd.DataFrame:
    """One row per (cell, *by*): mean of ln χ over the other index (μ_seeds or μ_nodes)."""
    return df.groupby([*CELL_KEYS, "f0", by])[list(METRICS)].mean().reset_index()


def row_summaries(df: pd.DataFrame, by: str) -> dict[str, pd.DataFrame]:
    """Per-f0 (ln) summaries of one central measure over the 27 cells.

    ``geomean`` (mean of the 27 cell means), P10/P90 of the aligned central
    measures, and the min/max of the 27 cell means.
    """
    means = central_measures(df, by)
    cols = list(METRICS)
    cell_means = means.groupby([*CELL_KEYS, "f0"])[cols].mean().groupby("f0")
    geomean = cell_means.mean().sort_index()
    cell_mu = means.groupby(CELL_KEYS)[cols].transform("mean")
    aligned = means[cols] - cell_mu + geomean.loc[means["f0"]].to_numpy()
    aligned_by_f0 = aligned.groupby(means["f0"])
    return {
        "geomean": geomean,
        "lo": aligned_by_f0.quantile(PCT[0] / 100),
        "hi": aligned_by_f0.quantile(PCT[1] / 100),
        "env_lo": cell_means.min(),
        "env_hi": cell_means.max(),
    }


def _aligned_pct(
    means: pd.DataFrame, mask: pd.Series, line: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-f0 P10/P90 (ln) of *means* rows in *mask*, each centred on its own cell mean
    and shifted to *line*."""
    cols = list(METRICS)
    dev = means[cols] - means.groupby(CELL_KEYS)[cols].transform("mean")
    f0 = means.loc[mask, "f0"]
    by_f0 = (dev[mask] + line.loc[f0].to_numpy()).groupby(f0)
    return by_f0.quantile(PCT[0] / 100), by_f0.quantile(PCT[1] / 100)


def within_seed_deviations(df: pd.DataFrame) -> pd.DataFrame:
    """Per row: ln χ minus its own seed mean, ln(χ_ij / exp(μ_seeds,j)), with cell keys."""
    cols = list(METRICS)
    out = df[[*CELL_KEYS, "f0"]].copy()
    out[cols] = df[cols] - df.groupby([*CELL_KEYS, "seed"])[cols].transform("mean")
    return out


def factor_level_summaries(
    seed_means: pd.DataFrame, node_means: pd.DataFrame, within: pd.DataFrame, factor: str
) -> dict[float, dict[str, pd.DataFrame]]:
    """Per level of *factor*: per-f0 (ln) geomean over its 9 cells, and the P10/P90 about
    it of the aligned seed means (seed-geomean scatter), aligned node means
    (node-geomean scatter) and within-seed deviations."""
    cols = list(METRICS)
    cell = seed_means.groupby([*CELL_KEYS, "f0"])[cols].mean().reset_index()
    out = {}
    for level in sorted(cell[factor].unique()):
        line = cell[cell[factor] == level].groupby("f0")[cols].mean().sort_index()
        seed_lo, seed_hi = _aligned_pct(seed_means, seed_means[factor] == level, line)
        node_lo, node_hi = _aligned_pct(node_means, node_means[factor] == level, line)
        w = within[within[factor] == level]
        by_f0 = (w[cols] + line.loc[w["f0"]].to_numpy()).groupby(w["f0"])
        out[float(level)] = {
            "geomean": line,
            "seed_lo": seed_lo,
            "seed_hi": seed_hi,
            "node_lo": node_lo,
            "node_hi": node_hi,
            "within_lo": by_f0.quantile(PCT[0] / 100),
            "within_hi": by_f0.quantile(PCT[1] / 100),
        }
    return out


def column_ylims(
    summ: dict[str, dict[str, pd.DataFrame]],
    keys: tuple[str, ...] = ("lo", "hi", "env_lo", "env_hi", "geomean"),
) -> dict:
    """Per-metric (lo, hi) in χ units covering the *keys* summaries and unity."""
    out = {}
    for m in METRICS:
        vals = [0.0]
        for s in summ.values():
            for key in keys:
                if key in s:
                    vals.extend(s[key][m].dropna())
        lo, hi = min(vals), max(vals)
        span = hi - lo
        out[m] = (float(np.exp(lo - Y_PAD[0] * span)), float(np.exp(hi + Y_PAD[1] * span)))
    return out


def _set_log_yaxis(
    ax: Axes,
    lims: tuple[float, float],
    metric: str,
    overrides: dict[str, tuple[float, ...]] = METRIC_YTICKS,
) -> None:
    ax.set_yscale("log")
    ax.set_ylim(*lims)
    default = NARROW_YTICKS if lims[1] / lims[0] < 2.0 else WIDE_YTICKS
    ticks = overrides.get(metric, default)
    ax.yaxis.set_major_locator(FixedLocator([t for t in ticks if lims[0] <= t <= lims[1]]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


def _set_f0_xaxis(
    ax: Axes,
    lims: tuple[float, float] = X_LIM,
    ticks: tuple[float, ...] = XTICKS,
    minor: tuple[float, ...] = XTICKS_MINOR,
) -> None:
    ax.set_xscale("log")
    ax.set_xlim(*lims)
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(FixedLocator(minor))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


def _legend_handles() -> list:
    return [
        Line2D(
            [0],
            [0],
            color="0.1",
            lw=DATA_LINEWIDTH,
            marker="o",
            ms=MARKER_SIZE + 0.6,
            label="Geomean",
        ),
        Line2D(
            [0],
            [0],
            color="0.35",
            ls="none",
            marker="|",
            ms=9,
            mew=BAR_LW,
            label=rf"$P_{{{PCT[0]}}}$–$P_{{{PCT[1]}}}$ about the cell mean",
        ),
        Patch(
            facecolor="0.35",
            alpha=BAND_ALPHA,
            edgecolor="none",
            label="Range of the 27 factorial design cells",
        ),
        Line2D(
            [0], [0], color=UNITY_COLOR, ls="--", lw=DATA_LINEWIDTH, label=r"$\chi = 1$ (2D = 1D)"
        ),
    ]


def plot_central_f0(summ: dict[str, dict[str, pd.DataFrame]], out_dir: Path) -> Path:
    ylims = column_ylims(summ)
    fig, axes = plt.subplots(
        len(ROW_ORDER),
        len(METRICS),
        figsize=(FIG_WIDTH, FIG_HEIGHT),
        sharex=True,
        sharey="col",
        constrained_layout=False,
    )
    fig.subplots_adjust(
        left=0.08,
        right=0.94,
        bottom=0.195,
        top=0.92,
        wspace=0.32,
        hspace=0.26,
    )
    for r, row in enumerate(ROW_ORDER):
        s = summ[row]
        for c, m in enumerate(METRICS):
            ax = axes[r, c]
            color = metric_color(m)
            x_env = s["env_lo"].index.to_numpy()
            ax.fill_between(
                x_env,
                np.exp(s["env_lo"][m]),
                np.exp(s["env_hi"][m]),
                color=color,
                alpha=BAND_ALPHA,
                lw=0,
                zorder=1,
            )
            ax.vlines(
                s["lo"].index,
                np.exp(s["lo"][m]),
                np.exp(s["hi"][m]),
                color=color,
                lw=BAR_LW,
                zorder=3,
            )
            ax.plot(
                s["geomean"].index,
                np.exp(s["geomean"][m]),
                "o-",
                color="0.1",
                ms=MARKER_SIZE,
                lw=DATA_LINEWIDTH,
                zorder=4,
            )
            ax.axhline(1.0, color=UNITY_COLOR, ls="--", lw=DATA_LINEWIDTH, zorder=0)
            _set_f0_xaxis(ax)
            _set_log_yaxis(ax, ylims[m], m)
            ax.tick_params(labelsize=TICK_LABELSIZE, which="both")
            ax.grid(True, which="major", axis="y", alpha=GRID_ALPHA, lw=0.6)
            ax.set_axisbelow(True)
            add_panel_label(ax, r * len(METRICS) + c, alpha=0.75)
            if r == 0:
                ax.set_title(metric_label(m), fontsize=LABEL_FONTSIZE, pad=4)
            if r == len(ROW_ORDER) - 1:
                ax.set_xlabel(r"$V_{s1}/4H$ (Hz)", fontsize=LABEL_FONTSIZE, labelpad=2)
            else:
                ax.tick_params(labelbottom=False)
        axes[r, 0].set_ylabel(r"$\chi$", fontsize=LABEL_FONTSIZE, labelpad=2)
    # Row strips in the right margin, centred on each row.
    for r, row in enumerate(ROW_ORDER):
        ax = axes[r, -1]
        ax.text(
            1.06,
            0.5,
            ROW_STRIPS[row],
            transform=ax.transAxes,
            rotation=-90,
            ha="left",
            va="center",
            multialignment="center",
            fontsize=TICK_LABELSIZE,
            linespacing=1.3,
            clip_on=False,
        )
    fig.legend(
        handles=_legend_handles(),
        loc="lower center",
        bbox_to_anchor=(0.51, 0.0),
        ncol=2,
        fontsize=TICK_LABELSIZE,
        frameon=False,
        columnspacing=1.5,
        handlelength=1.8,
        borderaxespad=0.0,
    )
    paths = save_figure(fig, "central_f0_samples", out_dir=out_dir)
    plt.close(fig)
    return paths[0]


def _level_color(k: int) -> str:
    return LEVEL_COLORS[k]


def _format_level(value: float) -> str:
    return f"{int(value)}" if float(value).is_integer() else f"{value:g}"


def _spread_handle(kind: str, role: str) -> Line2D:
    style = {
        "whisker": {"ms": 10, "mew": WHISKER_LW},
        "box": {"ms": 6, "mew": BOX_LW},
        "bar": {"ms": 7, "mew": WITHIN_BAR_LW, "alpha": WITHIN_BAR_ALPHA},
    }[role]
    return Line2D(
        [0],
        [0],
        color="0.25",
        ls="none",
        marker="|",
        label=f"{ROLE_LABELS[role]}: {SPREAD_LABELS[kind]}",
        **style,
    )


def plot_factor_columns(
    fsumm: dict[str, dict[float, dict[str, pd.DataFrame]]],
    out_dir: Path,
    stem: str,
    whisker: str,
    box: str,
    bar: str | None,
    level_idx: tuple[int, ...],
) -> Path:
    kinds = [k for k in (whisker, box, bar) if k]
    keys = ("geomean", *(f"{k}_{e}" for k in kinds for e in ("lo", "hi")))
    ylims = column_ylims(
        {f"{f}{lv}": s for f, levels in fsumm.items() for lv, s in levels.items()}, keys
    )
    dodge = LEVEL_DODGE if len(level_idx) == 3 else LAYER_DODGE
    offsets = (np.arange(len(level_idx)) - (len(level_idx) - 1) / 2) * dodge
    nrows, ncols = len(METRICS), len(COLUMN_FACTORS)
    fig, axes = plt.subplots(nrows, ncols, figsize=FACTOR_FIG_SIZE, sharex=True)
    bottom, top = (0.21 if bar else 0.19), 0.9
    fig.subplots_adjust(left=0.095, right=0.99, bottom=bottom, top=top, wspace=0.10, hspace=0.16)
    fig.text(
        0.008,
        (bottom + top) / 2,
        r"$\chi$ (log scale)",
        rotation=90,
        ha="left",
        va="center",
        fontsize=LABEL_FONTSIZE,
    )
    f0_cases = next(iter(next(iter(fsumm.values())).values()))["geomean"].index.to_numpy()
    case_positions = np.arange(len(f0_cases), dtype=float)
    for r, m in enumerate(METRICS):
        for c, f in enumerate(COLUMN_FACTORS):
            ax = axes[r, c]
            levels = list(fsumm[f].values())
            for k, off in zip(level_idx, offsets):
                s = levels[k]
                lc = _level_color(k)
                x = case_positions + off
                gm = np.exp(s["geomean"][m].to_numpy())
                ax.plot(
                    x,
                    gm,
                    ls=LEVEL_LINESTYLES[k],
                    color=lc,
                    marker=LEVEL_MARKERS[k],
                    ms=GM_TICK_SIZE,
                    markeredgecolor="0.15",
                    markeredgewidth=0.35,
                    lw=0.8,
                    zorder=5,
                )
                if bar:
                    ax.vlines(
                        x,
                        np.exp(s[f"{bar}_lo"][m]),
                        np.exp(s[f"{bar}_hi"][m]),
                        color=lc,
                        lw=WITHIN_BAR_LW,
                        alpha=WITHIN_BAR_ALPHA,
                        zorder=2.5,
                    )
                w_lo, w_hi = np.exp(s[f"{whisker}_lo"][m]), np.exp(s[f"{whisker}_hi"][m])
                ax.vlines(x, w_lo, w_hi, color=lc, lw=WHISKER_LW, zorder=3)
                for y in (w_lo, w_hi):
                    ax.hlines(
                        y,
                        x - WHISKER_CAP,
                        x + WHISKER_CAP,
                        color=lc,
                        lw=WHISKER_LW,
                        zorder=3,
                    )
                ax.vlines(
                    x,
                    np.exp(s[f"{box}_lo"][m]),
                    np.exp(s[f"{box}_hi"][m]),
                    color=lc,
                    lw=BOX_LW,
                    zorder=4,
                )
            ax.axhline(1.0, color=UNITY_COLOR, ls="--", lw=DATA_LINEWIDTH, zorder=1)
            ax.set_xlim(-0.55, len(case_positions) - 0.45)
            ax.set_xticks(case_positions)
            ax.set_xticklabels([f"{v + 1e-12:.2f}" for v in f0_cases])
            _set_log_yaxis(ax, ylims[m], m, FACTOR_YTICKS)
            ax.tick_params(labelsize=TICK_LABELSIZE, which="both")
            ax.grid(axis="x", color="0.85", lw=0.45, zorder=0)
            add_panel_label(ax, r * ncols + c, alpha=0.75)
            if c == 0:
                ax.set_ylabel(metric_label(m), fontsize=LABEL_FONTSIZE)
            else:
                ax.tick_params(labelleft=False)
            if r == nrows - 1:
                ax.set_xlabel(
                    r"Ordered $V_{s1}/4H$ cases (Hz)",
                    fontsize=LABEL_FONTSIZE,
                    labelpad=2,
                )
                ax.tick_params(axis="x", labelrotation=55, pad=1)
                for tick in ax.get_xticklabels():
                    tick.set_horizontalalignment("right")
    for c, (f, label) in enumerate(COLUMN_FACTORS.items()):
        handles = [
            Line2D(
                [0],
                [0],
                color=_level_color(k),
                ls=LEVEL_LINESTYLES[k],
                marker=LEVEL_MARKERS[k],
                ms=4,
                markeredgecolor="0.15",
                markeredgewidth=0.35,
                lw=0.8,
                label=_format_level(lv),
            )
            for k, lv in enumerate(fsumm[f])
            if k in level_idx
        ]
        leg = axes[0, c].legend(
            handles=handles,
            title=label,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=len(handles),
            frameon=False,
            fontsize=TICK_LABELSIZE,
            title_fontsize=LABEL_FONTSIZE,
            columnspacing=1.2,
            handlelength=1.8,
            borderaxespad=0.0,
        )
        leg.get_title().set_fontweight("normal")
    fig.legend(
        handles=[
            Line2D(
                [0],
                [0],
                color="0.2",
                ls="none",
                marker="o",
                ms=GM_TICK_SIZE,
                label="Central response (geomean of 9 cells)",
            ),
            _spread_handle(whisker, "whisker"),
            _spread_handle(box, "box"),
            *([_spread_handle(bar, "bar")] if bar else []),
            Line2D(
                [0],
                [0],
                color=UNITY_COLOR,
                ls="--",
                lw=DATA_LINEWIDTH,
                label=r"$\chi = 1$ (2D = 1D)",
            ),
        ],
        loc="lower center",
        bbox_to_anchor=(0.54, 0.0),
        ncol=2,
        fontsize=TICK_LABELSIZE,
        frameon=False,
        columnspacing=1.5,
        handlelength=1.8,
        borderaxespad=0.0,
    )
    paths = save_figure(fig, stem, out_dir=out_dir)
    plt.close(fig)
    return paths[0]


def build_summary_md(
    summ: dict[str, dict[str, pd.DataFrame]],
    fsumm: dict[str, dict[float, dict[str, pd.DataFrame]]],
    pdf: Path,
    factor_pdfs: list[Path],
) -> str:
    lines = [
        "# Central measures of χ versus site frequency",
        "",
        r"x: \(V_{s1}/(4H)\) over the nine (H, Vs1) cases. Rows:",
        "",
        r"- Seed means \(\mu_{\mathrm{seeds},j}\) — mean of \(\log\chi\) over the nodes of seed j",
        r"- Node means \(\mu_{\mathrm{nodes},i}\) — mean of \(\log\chi\) over the seeds at node i",
        "",
        "Each (H, Vs1) case summarises its 27 (r_h, CoV, a_hv) design cells. Black line: "
        "geomean over the 27 cells (the (H, Vs1) effect); band: range of the 27 cell "
        r"geomeans (the (r_h, CoV, a_hv) effect); bar: "
        rf"\(P_{{{PCT[0]}}}\)–\(P_{{{PCT[1]}}}\) of the seed (node) geomeans, each centred "
        "on its own cell mean and shifted to the line, so the bar is pure seed-geomean "
        "(node-geomean) scatter. Y-limits shared down each metric column.",
        "",
        rf"## \(P_{{{PCT[0]}}}\)–\(P_{{{PCT[1]}}}\) width of the aligned central measures "
        "(ln units)",
        "",
        "Median and maximum over the nine (H, Vs1) cases.",
        "",
        "| Central measure | Metric | Median width (ln) | Max width (ln) |",
        "| --- | --- | ---: | ---: |",
    ]
    for row in ROW_ORDER:
        s = summ[row]
        for m in METRICS:
            width = s["hi"][m] - s["lo"][m]
            lines.append(
                f"| {ROW_LABELS[row]} | {m} | {float(np.nanmedian(width)):.3f} "
                f"| {float(np.nanmax(width)):.3f} |"
            )
    lines += [
        "",
        "## Random-field parameters (factor figures)",
        "",
        "Per level, median over the nine (H, Vs1) cases of the level geomean (χ) and of the "
        rf"\(P_{{{PCT[0]}}}\)–\(P_{{{PCT[1]}}}\) widths (ln) about it: seed-geomean "
        "scatter (aligned seed geomeans), within-seed scatter (χ about its own seed "
        "geomean) and node-geomean scatter (aligned node geomeans).",
        "",
        "| Metric | Factor | Level | Median geomean | Between-seed | Within-seed "
        "| Node-geomean scatter |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in METRICS:
        for f, levels in fsumm.items():
            for lv, s in levels.items():
                gm = float(np.exp(np.nanmedian(s["geomean"][m])))
                widths = " | ".join(
                    f"{float(np.nanmedian(s[f'{k}_hi'][m] - s[f'{k}_lo'][m])):.3f}"
                    for k in ("seed", "within", "node")
                )
                lines.append(f"| {m} | {f} | {_format_level(lv)} | {gm:.3f} | {widths} |")
    lines += ["", "## Output", "", f"- `{pdf.name}`", *(f"- `{p.name}`" for p in factor_pdfs), ""]
    return "\n".join(lines)


def main() -> None:
    out_dir = figure_dir("chi_variables", "central_f0_samples")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Loading {DATA_PATH} …")
    df = load_log_ratios()
    print(f"  rows={len(df):,}")
    summ = {row: row_summaries(df, row) for row in ROW_ORDER}
    pdf = plot_central_f0(summ, out_dir)
    seed_means = central_measures(df, "seed")
    node_means = central_measures(df, "node")
    within = within_seed_deviations(df)
    fsumm = {f: factor_level_summaries(seed_means, node_means, within, f) for f in COLUMN_FACTORS}
    factor_pdfs = [
        plot_factor_columns(fsumm, out_dir, stem, whisker, box, bar, level_idx)
        for stem, (whisker, box, bar, level_idx) in FACTOR_FIGURES.items()
    ]
    md = out_dir / "summary.md"
    md.write_text(build_summary_md(summ, fsumm, pdf, factor_pdfs), encoding="utf-8")
    print(f"Wrote {md}")
    print(f"Done → {out_dir}")


if __name__ == "__main__":
    main()
