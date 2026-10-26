r"""Empirical main effects of the five design factors on the χ geomean.

One Nature-width figure under ``figure_dir("chi_variables", "geomean_main_effects")``;
rows = metrics, columns = design factors (same grid as ``factor_violins.py`` and
``variance_factor_effects.py``). Each panel, at each of the three factor levels:

- black line: main effect \(\exp(\bar\mu_\ell)\), with \(\bar\mu_\ell\) the mean of the cell
  means \(\mu\) over the 81 cells at level \(\ell\) — exact for the balanced 3^5 design,
  no model
- light band: P10–P90 of the per-seed geomeans \(\exp(\mu_{\mathrm{seeds},j})\) (between-seed)
- dark band: P10–P90 of the per-node geomeans \(\exp(\mu_{\mathrm{nodes},i})\) (persistent
  node effect)

Before the percentiles, each seed or node geomean of the 81 cells is centred on its
own cell mean and shifted to the main effect, \(\exp(\bar\mu_\ell + \mu_{\cdot,k} - \mu)\).
A band is then pure seed (or node) scatter; pooling raw geomeans would also smear
in the effects of the other four factors.

Factor levels are equally spaced (categorical): a_hv = 1, 10, 50 is unreadable
on a linear axis. Y is log, shared along each metric row.

Writes ``geomean_main_effects.pdf``, ``main_effects.csv`` and ``summary.md``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from config import (  # noqa: E402
    BOX_ROOT,
    DATA_LINEWIDTH,
    FACTORS,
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
CELL_KEYS = ["Vs1", "Height", "CoV", "rH", "aHV"]
STALE_PDFS = ("geomean_main_effects_seed.pdf", "geomean_main_effects_node.pdf")

PCT = (10, 90)
# Seed band first (wide, light); node band on top (narrow, darker).
KINDS = {
    "seed": {
        "by": "seed",
        "alpha": 0.20,
        "legend": r"between-seed: $\exp(\mu_{\mathrm{seeds}})$",
    },
    "node": {
        "by": "node",
        "alpha": 0.55,
        "legend": r"persistent node: $\exp(\mu_{\mathrm{nodes}})$",
    },
}

FACTOR_XLABELS = {
    "Vs1": r"$V_{s1}$ (m/s)",
    "Height": r"$H$ (m)",
    "CoV": "CoV",
    "rH": r"$r_h$ (m)",
    "aHV": r"$a_{hv}$",
}

ME_COLOR = "0.1"
ME_MARKER_SIZE = 2.6
UNITY_COLOR = "0.3"
# (bottom, top) padding as a fraction of the ln range; top leaves room for the panel letter.
Y_PAD = (0.06, 0.24)
WIDE_YTICKS = (0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0)
NARROW_YTICKS = (0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2)
METRIC_YTICKS = {
    "f_ratio": (0.9, 0.95, 1.0, 1.05),
    "abs_TF_ratio": (0.05, 0.1, 0.2, 0.5, 1.0),
    "PGA_ratio": (0.6, 0.8, 1.0),
    "PSA_ratio": (0.7, 0.8, 1.0),
    "Ia_ratio": (0.3, 0.5, 1.0),
}

Bands = dict[str, dict[str, dict[str, tuple[np.ndarray, np.ndarray]]]]


def load_log_ratios(path: Path = DATA_PATH) -> pd.DataFrame:
    """join_master rows with each metric as ln χ (NaN where χ ≤ 0 or missing)."""
    cols = [*CELL_KEYS, "channel", "seed", *METRICS]
    with h5py.File(path, "r") as f:
        g = f["master"]
        df = pd.DataFrame({c: np.asarray(g[c][()]) for c in cols})
    df = df.rename(columns={"channel": "node"})
    for m in METRICS:
        v = df[m].to_numpy(dtype=float)
        ok = np.isfinite(v) & (v > 0)
        df[m] = np.where(ok, np.log(np.where(ok, v, 1.0)), np.nan)
    return df


def kind_means(df: pd.DataFrame, by: str) -> pd.DataFrame:
    """Per (cell, *by*) mean of ln χ, plus its deviation from the cell mean."""
    means = df.groupby([*CELL_KEYS, by])[list(METRICS)].mean().reset_index()
    cell_mu = means.groupby(CELL_KEYS)[list(METRICS)].transform("mean")
    for m in METRICS:
        means[f"{m}_dev"] = means[m] - cell_mu[m]
    return means


def main_effects(df: pd.DataFrame) -> pd.DataFrame:
    """Long table: factor, level, metric, main effect (ln) over the cells at that level."""
    cell = df.groupby(CELL_KEYS)[list(METRICS)].mean().reset_index()
    rows = []
    for f in FACTORS:
        lvl = cell.groupby(f)[list(METRICS)].mean()
        for level, vals in lvl.iterrows():
            for m in METRICS:
                rows.append({"factor": f, "level": float(level), "metric": m, "ln_me": vals[m]})
    return pd.DataFrame(rows)


def level_clouds(
    means: pd.DataFrame, me: pd.DataFrame, metric: str, factor: str
) -> tuple[list[float], list[np.ndarray]]:
    """(levels, aligned ln clouds) for one panel."""
    sub = me[(me["factor"] == factor) & (me["metric"] == metric)].sort_values("level")
    levels = sub["level"].tolist()
    clouds = []
    for level, ln_me in zip(levels, sub["ln_me"]):
        dev = means.loc[means[factor] == level, f"{metric}_dev"].to_numpy()
        clouds.append(ln_me + dev[np.isfinite(dev)])
    return levels, clouds


def cloud_band(clouds: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """ln P10 and P90 of each level's aligned cloud."""
    lo = np.array([np.percentile(c, PCT[0]) if c.size else np.nan for c in clouds])
    hi = np.array([np.percentile(c, PCT[1]) if c.size else np.nan for c in clouds])
    return lo, hi


def row_ylims(bands: Bands, me: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """Per-metric (lo, hi) in χ units covering both bands, the main effects and unity."""
    out = {}
    for m in METRICS:
        vals = [0.0, *me.loc[me["metric"] == m, "ln_me"]]
        for per_metric in bands.values():
            for lo, hi in per_metric[m].values():
                vals.extend(lo[np.isfinite(lo)])
                vals.extend(hi[np.isfinite(hi)])
        lo, hi = min(vals), max(vals)
        span = hi - lo
        out[m] = (float(np.exp(lo - Y_PAD[0] * span)), float(np.exp(hi + Y_PAD[1] * span)))
    return out


def _set_log_yaxis(ax: plt.Axes, lims: tuple[float, float], metric: str) -> None:
    ax.set_yscale("log")
    ax.set_ylim(*lims)
    default = NARROW_YTICKS if lims[1] / lims[0] < 2.0 else WIDE_YTICKS
    ticks = [t for t in METRIC_YTICKS.get(metric, default) if lims[0] <= t <= lims[1]]
    if len(ticks) < 2:
        ticks = [t for t in default if lims[0] <= t <= lims[1]]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


def _format_level(value: float) -> str:
    return f"{int(value)}" if float(value).is_integer() else f"{value:g}"


def _draw_band(
    ax: plt.Axes, band: tuple[np.ndarray, np.ndarray], color: str, alpha: float, zorder: float
) -> None:
    lo, hi = band
    ax.fill_between(
        np.arange(lo.size), np.exp(lo), np.exp(hi), color=color, alpha=alpha, lw=0, zorder=zorder
    )


def _legend_handles() -> list:
    return [
        Line2D(
            [0],
            [0],
            color=ME_COLOR,
            marker="D",
            ms=ME_MARKER_SIZE,
            lw=DATA_LINEWIDTH,
            label="main effect (geomean of the 81 cells per level)",
        ),
        Patch(
            facecolor="0.45",
            alpha=KINDS["seed"]["alpha"],
            edgecolor="none",
            label=rf"$P_{{{PCT[0]}}}$–$P_{{{PCT[1]}}}$, {KINDS['seed']['legend']}",
        ),
        Patch(
            facecolor="0.45",
            alpha=KINDS["node"]["alpha"],
            edgecolor="none",
            label=rf"$P_{{{PCT[0]}}}$–$P_{{{PCT[1]}}}$, {KINDS['node']['legend']}",
        ),
        Line2D(
            [0], [0], color=UNITY_COLOR, ls="--", lw=DATA_LINEWIDTH, label=r"$\chi=1$ (2D = 1D)"
        ),
    ]


def plot_main_effects(
    bands: Bands,
    levels: dict[str, list[float]],
    me: pd.DataFrame,
    out_dir: Path,
) -> Path:
    ylims = row_ylims(bands, me)
    nrows, ncols = len(METRICS), len(FACTORS)
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize(height=6.5), sharex="col")
    fig.subplots_adjust(left=0.115, right=0.99, bottom=0.07, top=0.915, wspace=0.12, hspace=0.16)
    fig.text(
        0.008,
        (0.07 + 0.915) / 2,
        r"$\chi$ (log scale)",
        rotation=90,
        ha="left",
        va="center",
        fontsize=LABEL_FONTSIZE,
    )
    for r, m in enumerate(METRICS):
        color = metric_color(m)
        for c, f in enumerate(FACTORS):
            ax = axes[r, c]
            for z, (kind, spec) in enumerate(KINDS.items()):
                _draw_band(ax, bands[kind][m][f], color, spec["alpha"], zorder=2 + z)
            ln_me = me[(me["factor"] == f) & (me["metric"] == m)].sort_values("level")["ln_me"]
            ax.plot(
                range(len(ln_me)),
                np.exp(ln_me),
                "D-",
                color=ME_COLOR,
                ms=ME_MARKER_SIZE,
                lw=DATA_LINEWIDTH,
                zorder=4,
            )
            ax.axhline(1.0, color=UNITY_COLOR, ls="--", lw=DATA_LINEWIDTH, zorder=1)
            _set_log_yaxis(ax, ylims[m], m)
            ax.set_xlim(-0.35, len(levels[f]) - 0.65)
            ax.set_xticks(range(len(levels[f])))
            ax.set_xticklabels([_format_level(v) for v in levels[f]])
            ax.tick_params(labelsize=TICK_LABELSIZE)
            add_panel_label(ax, r * ncols + c, alpha=0.75)
            if c == 0:
                ax.set_ylabel(metric_label(m), fontsize=LABEL_FONTSIZE)
            else:
                ax.tick_params(labelleft=False)
            if r == nrows - 1:
                ax.set_xlabel(FACTOR_XLABELS[f], fontsize=LABEL_FONTSIZE)
            else:
                ax.tick_params(labelbottom=False)
    fig.legend(
        handles=_legend_handles(),
        loc="upper center",
        ncol=2,
        frameon=False,
        fontsize=TICK_LABELSIZE,
        bbox_to_anchor=(0.54, 0.997),
        columnspacing=1.5,
        handlelength=1.8,
    )
    paths = save_figure(fig, "geomean_main_effects", out_dir=out_dir)
    plt.close(fig)
    return paths[0]


def band_table(me: pd.DataFrame, bands: Bands, levels: dict[str, list[float]]) -> pd.DataFrame:
    """main_effects plus seed/node band limits (χ units) per factor, level and metric."""
    out = me.assign(chi_me=np.exp(me["ln_me"]))
    for kind in KINDS:
        lo_col, hi_col = [], []
        for _, row in out.iterrows():
            i = levels[row["factor"]].index(row["level"])
            lo, hi = bands[kind][row["metric"]][row["factor"]]
            lo_col.append(float(np.exp(lo[i])))
            hi_col.append(float(np.exp(hi[i])))
        out[f"{kind}_lo"] = lo_col
        out[f"{kind}_hi"] = hi_col
    return out


def build_summary_md(table: pd.DataFrame, written: Path) -> str:
    lines = [
        "# Empirical main effects on the χ geomean",
        "",
        r"Main effect \(\exp(\bar\mu_\ell)\): mean of the cell means \(\mu\) (log χ) over the 81 "
        "cells at each factor level; exact for the balanced 3^5 design, no model. Bands: "
        rf"\(P_{{{PCT[0]}}}\)–\(P_{{{PCT[1]}}}\) of the per-seed geomeans "
        r"\(\exp(\mu_{\mathrm{seeds}})\) (light, between-seed) and the per-node geomeans "
        r"\(\exp(\mu_{\mathrm{nodes}})\) (dark, persistent node effect), each centred on its own "
        "cell mean and shifted to the main effect, so a band is pure seed (node) scatter.",
        "",
        "## Main effects (χ units) and multiplicative range max/min over the three levels",
        "",
        "| Metric | Factor | Level 1 | Level 2 | Level 3 | max/min |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for m in METRICS:
        for f in FACTORS:
            sub = table[(table["factor"] == f) & (table["metric"] == m)].sort_values("level")
            vals = sub["chi_me"].to_numpy()
            cells = " | ".join(
                f"{v:.3f} ({_format_level(lv)})" for v, lv in zip(vals, sub["level"])
            )
            lines.append(f"| {m} | {f} | {cells} | {vals.max() / vals.min():.2f} |")
    lines += [
        "",
        rf"## Band widths \(\ln(P_{{{PCT[1]}}}/P_{{{PCT[0]}}})\) per level (ln units)",
        "",
        "| Metric | Factor | Level | Seed width | Node width | Seed / node |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for m in METRICS:
        for f in FACTORS:
            sub = table[(table["factor"] == f) & (table["metric"] == m)].sort_values("level")
            for _, r in sub.iterrows():
                ws = np.log(r["seed_hi"] / r["seed_lo"])
                wn = np.log(r["node_hi"] / r["node_lo"])
                ratio = ws / wn if wn > 0 else np.inf
                lines.append(
                    f"| {m} | {f} | {_format_level(r['level'])} | {ws:.3f} | {wn:.3f} "
                    f"| {ratio:.1f} |"
                )
    lines += ["", "## Outputs", "", f"- `{written.name}`", "- `main_effects.csv`", ""]
    return "\n".join(lines)


def main() -> None:
    out_dir = figure_dir("chi_variables", "geomean_main_effects")
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in STALE_PDFS:
        (out_dir / name).unlink(missing_ok=True)
    print(f"Loading {DATA_PATH} …")
    df = load_log_ratios()
    print(f"  rows={len(df):,}")
    me = main_effects(df)

    bands: Bands = {}
    levels: dict[str, list[float]] = {}
    for kind, spec in KINDS.items():
        means = kind_means(df, spec["by"])
        bands[kind] = {m: {} for m in METRICS}
        for m in METRICS:
            for f in FACTORS:
                lv, clouds = level_clouds(means, me, m, f)
                levels[f] = lv
                bands[kind][m][f] = cloud_band(clouds)

    table = band_table(me, bands, levels)
    table.to_csv(out_dir / "main_effects.csv", index=False)
    pdf = plot_main_effects(bands, levels, me, out_dir)
    md = out_dir / "summary.md"
    md.write_text(build_summary_md(table, pdf), encoding="utf-8")
    print(f"Wrote {md}")
    print(f"Done → {out_dir}")


if __name__ == "__main__":
    main()
