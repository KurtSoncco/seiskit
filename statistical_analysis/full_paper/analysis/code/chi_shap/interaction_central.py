"""Interaction figures for the site-average NGBoost location head.

Figure 1 is Friedman H for every factor pair and response metric. Figure 2 is
the centered second-order ALE of the strongest pair for each metric. Figure 3
is the conditional mean of the predicted location for the two strongest pairs
of each metric, drawn as the dispersion interaction lines
(``ale_variability_interactions.py``): the factor with the larger
one-dimensional ALE range on the horizontal axis, the other factor as three
series, each point averaged over the remaining factors. The statistic is
labeled Friedman H, with a bold H, so it is not confused with soil thickness.

Writes ``friedman_H_central.pdf``, ``ale_2d_central.pdf`` and
``ale_central_interactions.pdf`` under
``figure_dir("chi_shap", "ale_central_interactions")``.
"""

from __future__ import annotations

import string
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, MaxNLocator

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ale_2d import ale_2d  # noqa: E402
from ale_effects import grid_sample  # noqa: E402
from ale_variability_interactions import MARKERS, level_shades  # noqa: E402
from common import FEATURE_DISPLAY, METRICS, NGB_FEATURES, format_level, out_dir  # noqa: E402
from heads import head_predictor  # noqa: E402
from plot_interactions import compute as compute_friedman_h  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from config import (  # noqa: E402
    LABEL_FONTSIZE,
    TICK_LABELSIZE,
    apply_full_paper_style,
    factor_color,
    figure_dir,
    metric_label,
    save_figure,
)

from seiskit.plot_config import get_crameri_cmap  # noqa: E402

apply_full_paper_style(auto_format=True, frame="open", grid=False)

H_LABEL = r"Friedman $\mathbf{H}$"


def pair_order() -> list[tuple[str, str]]:
    return [(a, b) for i, a in enumerate(NGB_FEATURES) for b in NGB_FEATURES[i + 1 :]]


def _pair_text(a: str, b: str) -> str:
    return rf"{FEATURE_DISPLAY[a]} $\times$ {FEATURE_DISPLAY[b]}"


def load_head_h(head: str) -> pd.DataFrame:
    """Read cached Friedman H values of one head, recomputing them when the cache is absent."""
    cache = figure_dir("chi_shap", "interactions") / "friedman_H_pairs.csv"
    if cache.is_file():
        tab = pd.read_csv(cache)
    else:
        tab = compute_friedman_h()
        tab.to_csv(cache, index=False)
    sub = tab[tab["head"] == head].copy()
    if set(sub["metric"]) != set(METRICS):
        raise RuntimeError(f"Friedman H cache is missing a response metric for {head}.")
    return sub


def load_location_h() -> pd.DataFrame:
    return load_head_h("mu")


def h_matrix(tab: pd.DataFrame) -> np.ndarray:
    """Friedman H of one head as metrics by factor pairs."""
    pairs = pair_order()
    values = np.full((len(METRICS), len(pairs)), np.nan)
    for i, metric in enumerate(METRICS):
        sub = tab[tab["metric"] == metric].set_index(["feature_i", "feature_j"])
        for j, pair in enumerate(pairs):
            values[i, j] = float(sub.loc[pair, "H"])
    return values


def draw_friedman(ax, values: np.ndarray, vmax: float, *, pair_labels: bool = True):
    """Annotated Friedman H heatmap with the largest pair of each row boxed."""
    cmap = get_crameri_cmap("batlow")
    image = ax.imshow(
        values,
        cmap=cmap,
        vmin=0.0,
        vmax=vmax,
        aspect="auto",
        interpolation="nearest",
    )
    for i in range(values.shape[0]):
        if np.any(np.isfinite(values[i])):
            winner = int(np.nanargmax(values[i]))
            for edge, width in (("white", 2.0), ("0.05", 0.9)):
                ax.add_patch(
                    Rectangle(
                        (winner - 0.5, i - 0.5),
                        1.0,
                        1.0,
                        fill=False,
                        edgecolor=edge,
                        linewidth=width,
                        zorder=5,
                    )
                )
        for j in range(values.shape[1]):
            if not np.isfinite(values[i, j]):
                continue
            # batlow runs dark to light, so the text color follows cell luminance.
            r, g, b, _ = cmap(min(values[i, j] / vmax, 1.0))
            dark_cell = 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.42
            ax.text(
                j,
                i,
                f"{values[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if dark_cell else "0.08",
            )
    pairs = pair_order()
    if pair_labels:
        ax.set_xticks(
            range(len(pairs)),
            [_pair_text(*pair) for pair in pairs],
            rotation=40,
            ha="right",
            rotation_mode="anchor",
            fontsize=TICK_LABELSIZE,
        )
    else:
        ax.set_xticks(range(len(pairs)), [])
    ax.set_yticks(
        range(len(METRICS)),
        [metric_label(metric, log=True) for metric in METRICS],
        fontsize=LABEL_FONTSIZE,
    )
    ax.tick_params(length=0, pad=2)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.6)
    return image


def plot_friedman(tab: pd.DataFrame, out: Path) -> None:
    """Heatmap of Friedman H on the location head, metrics by factor pairs."""
    fig, ax = plt.subplots(figsize=(7.0, 3.25))
    image = draw_friedman(ax, h_matrix(tab), 0.50)
    cbar = fig.colorbar(image, ax=ax, fraction=0.034, pad=0.02)
    cbar.set_label(H_LABEL, fontsize=LABEL_FONTSIZE)
    cbar.ax.tick_params(labelsize=TICK_LABELSIZE, length=2.0, width=0.6)
    fig.subplots_adjust(left=0.10, right=0.947, top=0.975, bottom=0.16)
    save_figure(fig, "friedman_H_central", out_dir=out)
    plt.close(fig)


def _effect_text(value: float, vmax: float) -> str:
    return f"{value:.3f}" if vmax < 0.05 else f"{value:.2f}"


def compute_dominant_surfaces(
    tab: pd.DataFrame, raw: dict[str, np.ndarray]
) -> pd.DataFrame:
    """Second-order ALE for the factor pair with the largest Friedman H."""
    X, _ = grid_sample()
    index = {feature: i for i, feature in enumerate(NGB_FEATURES)}
    rows: list[dict] = []
    for metric in METRICS:
        sub = tab[tab["metric"] == metric].sort_values("H", ascending=False).iloc[0]
        feature_i = str(sub["feature_i"])
        feature_j = str(sub["feature_j"])
        print(f"2D ALE mu {metric} {feature_i} x {feature_j} ...")
        _, _, effect = ale_2d(
            head_predictor("mu", metric),
            X,
            index[feature_i],
            index[feature_j],
        )
        for a, level_i in enumerate(raw[feature_i]):
            for b, level_j in enumerate(raw[feature_j]):
                rows.append(
                    {
                        "metric": metric,
                        "feature_i": feature_i,
                        "feature_j": feature_j,
                        "H": float(sub["H"]),
                        "level_i": float(level_i),
                        "level_j": float(level_j),
                        "effect": float(effect[a, b]),
                    }
                )
    return pd.DataFrame(rows)


def _surface_matrix(sub: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    grid = sub.pivot(index="level_i", columns="level_j", values="effect")
    grid = grid.sort_index().sort_index(axis=1)
    return (
        grid.index.to_numpy(dtype=float),
        grid.columns.to_numpy(dtype=float),
        grid.to_numpy(dtype=float),
    )


def plot_surfaces(table: pd.DataFrame, out: Path) -> None:
    """Draw the dominant interaction of each metric in two rows."""
    fig = plt.figure(figsize=(7.0, 4.55))
    gs = fig.add_gridspec(
        2,
        6,
        wspace=0.85,
        hspace=0.72,
        left=0.07,
        right=0.985,
        top=0.94,
        bottom=0.13,
    )
    slots = ((0, 0), (0, 2), (0, 4), (1, 1), (1, 3))
    cmap = get_crameri_cmap("vik")
    for i, metric in enumerate(METRICS):
        sub = table[table["metric"] == metric]
        feature_i = str(sub["feature_i"].iloc[0])
        feature_j = str(sub["feature_j"].iloc[0])
        strength = float(sub["H"].iloc[0])
        levels_i, levels_j, effect = _surface_matrix(sub)
        row, col = slots[i]
        ax = fig.add_subplot(gs[row, col : col + 2])
        vmax = max(float(np.max(np.abs(effect))), 1e-6)
        ax.imshow(
            effect,
            cmap=cmap,
            norm=TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax),
            origin="lower",
            aspect="auto",
            interpolation="nearest",
        )
        for a in range(effect.shape[0]):
            for b in range(effect.shape[1]):
                ax.text(
                    b,
                    a,
                    _effect_text(float(effect[a, b]), vmax),
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if abs(effect[a, b]) > 0.55 * vmax else "0.08",
                )
        ax.set_xticks(range(len(levels_j)), [format_level(v) for v in levels_j])
        ax.set_yticks(range(len(levels_i)), [format_level(v) for v in levels_i])
        xlabel = ax.set_xlabel(
            FEATURE_DISPLAY[feature_j] + "\n" + rf"Friedman $\mathbf{{H}}={strength:.2f}$",
            fontsize=8,
            labelpad=3,
        )
        xlabel.set_linespacing(1.35)
        ax.set_ylabel(FEATURE_DISPLAY[feature_i], fontsize=LABEL_FONTSIZE, labelpad=2)
        ax.tick_params(labelsize=TICK_LABELSIZE, length=2.0, width=0.6, pad=1.0)
        ax.set_title(
            f"({string.ascii_lowercase[i]}) {metric_label(metric, log=True)}",
            fontsize=LABEL_FONTSIZE,
            pad=3,
        )
    save_figure(fig, "ale_2d_central", out_dir=out)
    plt.close(fig)


def _mu_ranges() -> dict[tuple[str, str], float]:
    path = figure_dir("chi_shap", "ale_effects") / "ale_effect_range.csv"
    table = pd.read_csv(path)
    table = table[table["head"] == "mu"]
    return {
        (row.metric, row.feature): float(row.effect_range)
        for row in table.itertuples(index=False)
    }


def compute_conditional_mu(tab: pd.DataFrame, raw: dict[str, np.ndarray]) -> pd.DataFrame:
    """Mean predicted location at each level pair of the two strongest Friedman H pairs."""
    ranges = _mu_ranges()
    X, _ = grid_sample()
    index = {feature: i for i, feature in enumerate(NGB_FEATURES)}
    rows: list[dict] = []
    for metric in METRICS:
        print(f"predict mu {metric} ...")
        pred = np.asarray(head_predictor("mu", metric)(X), dtype=float)
        top = tab[tab["metric"] == metric].sort_values("H", ascending=False).head(2)
        for rank, pair in enumerate(top.itertuples(index=False), start=1):
            left, right = str(pair.feature_i), str(pair.feature_j)
            if ranges[(metric, left)] >= ranges[(metric, right)]:
                x_feature, series_feature = left, right
            else:
                x_feature, series_feature = right, left
            x_values = X[:, index[x_feature]]
            series_values = X[:, index[series_feature]]
            x_codes = np.unique(x_values)
            series_codes = np.unique(series_values)
            for ix, x_level in enumerate(raw[x_feature]):
                for js, series_level in enumerate(raw[series_feature]):
                    mask = (x_values == x_codes[ix]) & (series_values == series_codes[js])
                    rows.append(
                        {
                            "metric": metric,
                            "rank": rank,
                            "H": float(pair.H),
                            "x_feature": x_feature,
                            "series_feature": series_feature,
                            "x_level": float(x_level),
                            "series_level": float(series_level),
                            "conditional": float(pred[mask].mean()),
                            "grid_mean": float(pred.mean()),
                        }
                    )
    return pd.DataFrame(rows)


def plot_conditional(table: pd.DataFrame, out: Path) -> None:
    """Five metrics by the two strongest Friedman H pairs of the location head."""
    fig = plt.figure(figsize=(7.0, 6.6))
    gs = fig.add_gridspec(
        len(METRICS),
        2,
        hspace=0.50,
        wspace=0.05,
        left=0.105,
        right=0.995,
        top=0.972,
        bottom=0.042,
    )
    axes = np.array(
        [[fig.add_subplot(gs[row, col]) for col in range(2)] for row in range(len(METRICS))]
    )
    letters = iter(string.ascii_lowercase)
    for row, metric in enumerate(METRICS):
        panels = [
            table[(table["metric"] == metric) & (table["rank"] == rank)] for rank in (1, 2)
        ]
        low = min(float(panel["conditional"].min()) for panel in panels)
        high = max(float(panel["conditional"].max()) for panel in panels)
        span = max(high - low, 0.05)
        # Headroom above the data holds the one-row legend.
        limits = (low - 0.08 * span, high + 0.45 * span)
        for col, panel in enumerate(panels):
            ax = axes[row, col]
            x_feature = str(panel["x_feature"].iloc[0])
            series_feature = str(panel["series_feature"].iloc[0])
            strength = float(panel["H"].iloc[0])
            x_levels = np.sort(panel["x_level"].unique())
            series_levels = np.sort(panel["series_level"].unique())
            colors = level_shades(factor_color(series_feature))
            xpos = np.arange(len(x_levels))
            for js, series_level in enumerate(series_levels):
                piece = panel[panel["series_level"] == series_level].set_index("x_level")
                y = np.array([float(piece.loc[level, "conditional"]) for level in x_levels])
                ax.plot(
                    xpos,
                    y,
                    color=colors[js],
                    marker=MARKERS[js],
                    markersize=3.4,
                    linewidth=0.9,
                    label=format_level(series_level),
                    zorder=3,
                )
            ax.axhline(
                float(panel["grid_mean"].iloc[0]),
                color="0.45",
                linewidth=0.6,
                linestyle=":",
                zorder=1,
            )
            ax.set_ylim(*limits)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.set_xlim(-0.35, len(x_levels) - 0.65)
            ax.tick_params(labelsize=6, pad=1, length=2.0, width=0.5)
            ax.set_xticks(xpos, [format_level(level) for level in x_levels])
            ax.set_xlabel(FEATURE_DISPLAY[x_feature], fontsize=7, labelpad=1.0)
            if col == 1:
                ax.tick_params(axis="y", labelleft=False)
            pair = rf"{FEATURE_DISPLAY[x_feature]}$\times${FEATURE_DISPLAY[series_feature]}"
            ax.set_title(
                rf"({next(letters)}) {pair}, Friedman $\mathbf{{H}}={strength:.2f}$",
                fontsize=7,
                pad=1,
            )
            legend = ax.legend(
                loc="upper center",
                ncol=len(series_levels),
                fontsize=5.5,
                frameon=False,
                borderpad=0.1,
                borderaxespad=0.15,
                handlelength=1.4,
                columnspacing=0.8,
                handletextpad=0.3,
            )
            legend.set_zorder(5)
    top_row = axes[0, 0].get_position()
    bottom_row = axes[-1, 0].get_position()
    fig.text(
        0.010,
        (top_row.y1 + bottom_row.y0) / 2,
        r"Conditional $\mu$ for:",
        rotation=90,
        ha="center",
        va="center",
        fontsize=LABEL_FONTSIZE,
    )
    for row, metric in enumerate(METRICS):
        bounds = axes[row, 0].get_position()
        fig.text(
            0.036,
            bounds.y0 + bounds.height / 2,
            metric_label(metric, log=True),
            rotation=90,
            ha="center",
            va="center",
            fontsize=8,
        )
    save_figure(fig, "ale_central_interactions", out_dir=out)
    plt.close(fig)


def main() -> None:
    out = out_dir("ale_central_interactions")
    force = "--force" in sys.argv
    location = load_location_h()
    location.to_csv(out / "friedman_H_central.csv", index=False)
    plot_friedman(location, out)
    surface_path = out / "ale_2d_central.csv"
    if surface_path.is_file() and not force:
        surfaces = pd.read_csv(surface_path)
    else:
        _, raw = grid_sample()
        surfaces = compute_dominant_surfaces(location, raw)
        surfaces.to_csv(surface_path, index=False)
    plot_surfaces(surfaces, out)
    conditional_path = out / "conditional_mu.csv"
    if conditional_path.is_file() and not force:
        conditional = pd.read_csv(conditional_path)
    else:
        _, raw = grid_sample()
        conditional = compute_conditional_mu(location, raw)
        conditional.to_csv(conditional_path, index=False)
    plot_conditional(conditional, out)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
