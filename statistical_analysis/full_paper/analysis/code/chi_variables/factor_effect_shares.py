r"""Which design factors control the centre and which control the scatter of χ.

Model-free variance shares over the balanced 3^5 design (243 cells). One 1×3
figure, all taken from the simulations (not from NGBoost):

- \(\mu\) — cell mean of \(\log\chi\) (``ln_chi_bar``)
- \(\sigma_{\mathrm{between}}\) — SD of the seed means (``s_mu``)
- \(\sigma_{\mathrm{within}}\) — RMS within-seed SD (``s_W_bar``)

The share of across-cell sum of squares explained by each factor's main effect,
\(SS_f/SS_{\mathrm{total}}\), is exact for this orthogonal design. Bars show
main-effect shares only (no interaction remainder). The scatter charts use
\(\sigma\), not \(\log\sigma\).

Reads ``cell_summary.csv`` (``central_variability.py``) and writes
``factor_effect_shares.pdf`` (1×3), ``factor_effect_shares.csv`` and
``summary.md`` under
``figure_dir("chi_variables", "factor_effect_shares")``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from config import (  # noqa: E402
    FACTORS,
    LABEL_FONTSIZE,
    METRICS,
    TICK_LABELSIZE,
    apply_full_paper_style,
    factor_color,
    figsize,
    figure_dir,
    metric_label,
    save_figure,
)

apply_full_paper_style(auto_format=True, frame="open", grid=False)

QUANTITIES = {
    "mu_seeds": {
        "col": "ln_chi_bar",
        "title": r"$\mu$",
    },
    "sigma_between": {
        "col": "s_mu",
        "title": r"$\sigma_{\mathrm{between}}$",
    },
    "sigma_within": {
        "col": "s_W_bar",
        "title": r"$\sigma_{\mathrm{within}}$",
    },
}
# Single 1×3 figure: centre once, then the two scatter panels.
FIGURES = {
    "factor_effect_shares": ("mu_seeds", "sigma_between", "sigma_within"),
}
LAYOUT = {
    "shape": (1, 3),
    "height": 2.2,
    "adjust": {"left": 0.125, "right": 0.985, "bottom": 0.2, "top": 0.8, "wspace": 0.07},
}
FACTOR_LABELS = {
    "Vs1": r"$V_{s1}$",
    "Height": r"$H$",
    "CoV": "CoV",
    "rH": r"$r_h$",
    "aHV": r"$a_{hv}$",
}
BAR_HEIGHT = 0.7
# Shares below this (%) are not annotated inside their segment.
LABEL_MIN_PCT = 9
XTICKS = (0, 25, 50, 75, 100)
STALE_STEMS = (
    "factor_effect_shares_sd",
    "factor_effect_shares_collapsed",
    "factor_mu_seeds",
    "factor_mu_nodes",
    "factor_sigma_between",
    "factor_sigma_within",
)


def _label_ink(fill: str) -> str:
    """Dark ink on light fills (yellow, cyan, gray), white on the darker ones."""
    r, g, b = to_rgb(fill)
    return "0.15" if 0.299 * r + 0.587 * g + 0.114 * b > 0.6 else "white"


def load_cell_summary() -> pd.DataFrame:
    path = figure_dir("chi_variables", "central_variability") / "cell_summary.csv"
    return pd.read_csv(path)


def effect_shares(df: pd.DataFrame) -> pd.DataFrame:
    """Long table: metric, quantity, factor, share in % of SS_total."""
    rows = []
    for m in METRICS:
        sub = df[df["metric"] == m]
        if len(sub) != 3 ** len(FACTORS):
            raise ValueError(f"{m}: expected a full 3^5 design, got {len(sub)} cells")
        for q, spec in QUANTITIES.items():
            y = sub[spec["col"]].to_numpy(dtype=float)
            ss_total = float(np.sum((y - y.mean()) ** 2))
            for f in FACTORS:
                level_mean = pd.Series(y, index=sub.index).groupby(sub[f]).transform("mean")
                share = float(np.sum((level_mean.to_numpy() - y.mean()) ** 2)) / ss_total
                rows.append({"metric": m, "quantity": q, "factor": f, "share_pct": 100 * share})
    return pd.DataFrame(rows)


def plot_shares(
    shares: pd.DataFrame, out_dir: Path, stem: str = "factor_effect_shares"
) -> list[Path]:
    """Grid of share charts for the quantities listed in ``FIGURES[stem]``."""
    nrows, ncols = LAYOUT["shape"]
    adjust = LAYOUT["adjust"]
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=figsize(height=LAYOUT["height"]),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    fig.subplots_adjust(**adjust)
    ypos = np.arange(len(METRICS))[::-1]
    parts = list(FACTORS)
    for i, (ax, q) in enumerate(zip(axes.ravel(), FIGURES[stem])):
        sub = shares[shares["quantity"] == q]
        left = np.zeros(len(METRICS))
        for part in parts:
            vals = np.array(
                [
                    sub[(sub["metric"] == m) & (sub["factor"] == part)]["share_pct"].iloc[0]
                    for m in METRICS
                ]
            )
            color = factor_color(part)
            ax.barh(
                ypos,
                vals,
                left=left,
                height=BAR_HEIGHT,
                color=color,
                edgecolor="white",
                linewidth=0.5,
                hatch="",  # opt out of the style's auto-hatching: numbers sit on the bars
            )
            for y, v, x0 in zip(ypos, vals, left):
                if v >= LABEL_MIN_PCT:
                    ax.text(
                        x0 + v / 2,
                        y,
                        f"{v:.0f}",
                        ha="center",
                        va="center",
                        fontsize=TICK_LABELSIZE - 1,
                        color=_label_ink(color),
                    )
            left += vals
        ax.set_xlim(0, 100)
        ax.set_xticks(XTICKS)
        ax.set_ylim(ypos.min() - 0.5, ypos.max() + 0.5)
        # Panel letter leads the title: the bars leave no free corner inside the axes.
        letter = rf"$\mathbf{{({'abc'[i]})}}$ "
        ax.set_title(letter + QUANTITIES[q]["title"], fontsize=LABEL_FONTSIZE, pad=3)
        ax.tick_params(labelsize=TICK_LABELSIZE)
        # End labels sit inside the axis so 100 is not clipped at the figure edge
        # and does not run into the neighboring panel's 0.
        tick_labels = ax.xaxis.get_majorticklabels()
        if tick_labels:
            tick_labels[0].set_horizontalalignment("left")
            tick_labels[-1].set_horizontalalignment("right")
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        if i % ncols == 0:
            ax.set_yticks(ypos)
            ax.set_yticklabels(
                [metric_label(m, log=True) for m in METRICS], fontsize=LABEL_FONTSIZE
            )
        else:
            ax.tick_params(labelleft=False)
        # Three narrow panels cannot each hold the label; the middle one carries it.
        if i == ncols // 2:
            ax.set_xlabel("Share of across-cell variation (%)", fontsize=TICK_LABELSIZE)
    handles = [Patch(facecolor=factor_color(f), label=FACTOR_LABELS[f]) for f in FACTORS]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=len(handles),
        frameon=False,
        fontsize=TICK_LABELSIZE,
        bbox_to_anchor=((adjust["left"] + adjust["right"]) / 2, 1.0),
        borderaxespad=0.2,
        handlelength=1.2,
        columnspacing=1.2,
    )
    written = save_figure(fig, stem, out_dir=out_dir)
    plt.close(fig)
    return written


def build_summary_md(shares: pd.DataFrame, pdfs: list[Path]) -> str:
    wide = shares.pivot_table(
        index=["metric", "quantity"], columns="factor", values="share_pct", sort=False
    )[list(FACTORS)]
    lines = [
        "# Factor effect shares: centre vs scatter",
        "",
        r"Main-effect share \(SS_f/SS_{\mathrm{total}}\) (%) of each cell-level quantity over the "
        "243 cells (exact for the orthogonal 3^5 design). Bars show the five main-effect shares "
        "only; interaction remainder is omitted. "
        r"\(\mu\) is the cell mean of \(\log\chi\) (`ln_chi_bar`). "
        r"\(\sigma_{\mathrm{between}}\) and \(\sigma_{\mathrm{within}}\) are the cell standard "
        "deviations (`s_mu`, `s_W_bar`), not their logarithms.",
        "",
        "| Metric | Quantity | " + " | ".join(FACTORS) + " |",
        "| --- | --- | " + " | ".join("---:" for _ in FACTORS) + " |",
    ]
    for (m, q), row in wide.iterrows():
        lines.append(f"| {m} | {q} | " + " | ".join(f"{v:.0f}" for v in row) + " |")
    lines += ["", "## Output", ""]
    lines += [f"- `{p.name}`" for p in pdfs]
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    out_dir = figure_dir("chi_variables", "factor_effect_shares")
    out_dir.mkdir(parents=True, exist_ok=True)
    shares = effect_shares(load_cell_summary())
    shares.to_csv(out_dir / "factor_effect_shares.csv", index=False)
    pdfs = [p for stem in FIGURES for p in plot_shares(shares, out_dir, stem)]
    for stale_stem in STALE_STEMS:
        for ext in (".pdf", ".png", ".svg"):
            stale = out_dir / f"{stale_stem}{ext}"
            if stale.exists():
                stale.unlink()
    md = out_dir / "summary.md"
    md.write_text(build_summary_md(shares, pdfs), encoding="utf-8")
    print(f"Wrote {md}")


if __name__ == "__main__":
    main()
