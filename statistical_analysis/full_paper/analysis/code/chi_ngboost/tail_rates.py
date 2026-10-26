"""One-sided tail check on held-out seeds for the two hierarchical models.

PI90 coverage is two-sided: 5%/5% misses and 8%/2% misses both score 0.90.
This reports the empirical fraction below the predicted 5% quantile and above
the predicted 95% quantile separately (nominal 0.05 each), with Wilson 95%
intervals, for

- the seed-mean model (target μ_seeds,j; ``chi_ngboost/seed_mean``), and
- the within-seed spread model (target log σ_within,j; ``chi_ngboost/spread/within``),

overall per metric and per design-factor level. Reads the ``test_predictions.csv``
files written by ``train_seed_mean.py`` and ``train_spread.py``; writes under
``figure_dir("chi_ngboost", "tail_rates")``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FACTORS, METRICS, out_dir  # noqa: E402

Z05 = float(stats.norm.ppf(0.05))
Z95 = float(stats.norm.ppf(0.95))
NOMINAL = 0.05

MODELS = {
    "seed_mean": ("seed_mean", "y", r"seed mean \(\mu_{\mathrm{seeds},j}\)"),
    "spread_within": ("spread/within", "Z", r"\(\log\sigma_{\mathrm{within},j}\)"),
}


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1.0 + z**2 / n
    centre = (p + z**2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return float(centre - half), float(centre + half)


def tail_rates(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> dict[str, float]:
    """Fractions of *y* below μ + z_{0.05}σ and above μ + z_{0.95}σ, with Wilson CIs."""
    y, mu, sigma = (np.asarray(a, dtype=float) for a in (y, mu, sigma))
    ok = np.isfinite(y) & np.isfinite(mu) & np.isfinite(sigma)
    y, mu, sigma = y[ok], mu[ok], sigma[ok]
    n = int(len(y))
    below = int(np.sum(y < mu + Z05 * sigma))
    above = int(np.sum(y > mu + Z95 * sigma))
    lo_b, hi_b = wilson(below, n)
    lo_a, hi_a = wilson(above, n)
    return {
        "n_tail": n,
        "frac_below_q05": below / n if n else np.nan,
        "frac_below_q05_lo": lo_b,
        "frac_below_q05_hi": hi_b,
        "frac_above_q95": above / n if n else np.nan,
        "frac_above_q95_lo": lo_a,
        "frac_above_q95_hi": hi_a,
    }


def _flag(lo: float, hi: float) -> str:
    if hi < NOMINAL:
        return "below nominal"
    if lo > NOMINAL:
        return "above nominal"
    return ""


def main() -> None:
    from config import figure_dir

    out = out_dir("tail_rates")
    overall, by_level = [], []
    for model, (sub, ycol, _) in MODELS.items():
        path = figure_dir("chi_ngboost", *sub.split("/")) / "test_predictions.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}; train the {model} model first.")
        pred = pd.read_csv(path)
        for metric in METRICS:
            p = pred[pred["metric"] == metric]
            if p.empty:
                continue
            r = tail_rates(p[ycol], p["mu"], p["sigma"])
            overall.append({"model": model, "metric": metric, **r})
            for f in FACTORS:
                for level, g in p.groupby(f):
                    by_level.append(
                        {
                            "model": model,
                            "metric": metric,
                            "factor": f,
                            "level": float(level),
                            **tail_rates(g[ycol], g["mu"], g["sigma"]),
                        }
                    )
    tab = pd.DataFrame(overall)
    lev = pd.DataFrame(by_level)
    for t in (tab, lev):
        t["flag_lower"] = [
            _flag(a, b) for a, b in zip(t["frac_below_q05_lo"], t["frac_below_q05_hi"])
        ]
        t["flag_upper"] = [
            _flag(a, b) for a, b in zip(t["frac_above_q95_lo"], t["frac_above_q95_hi"])
        ]
    tab.to_csv(out / "tail_rates.csv", index=False)
    lev.to_csv(out / "tail_rates_by_level.csv", index=False)

    flagged = lev[(lev["flag_lower"] != "") | (lev["flag_upper"] != "")]
    show = [
        "model",
        "metric",
        "n_tail",
        "frac_below_q05",
        "frac_below_q05_lo",
        "frac_below_q05_hi",
        "frac_above_q95",
        "frac_above_q95_lo",
        "frac_above_q95_hi",
        "flag_lower",
        "flag_upper",
    ]
    lines = [
        "# One-sided tail rates on held-out seeds",
        "",
        "PI90 coverage cannot tell 5%/5% misses from 8%/2% misses. Each tail is checked "
        "separately against its nominal 0.05.",
        "",
        "- Seed-mean model: target \\(\\mu_{\\mathrm{seeds},j}\\), one row per (cell, held-out seed).",
        "- Within-seed spread model: target \\(\\log\\sigma_{\\mathrm{within},j}\\), one row per "
        "(cell, held-out seed); "
        "f0 not modelled.",
        "- Intervals: Wilson 95% on the binomial count. A flag means the interval excludes 0.05.",
        "- Rows within a cell share the cell's prediction, so per-level intervals are optimistic "
        "about independence across seeds only, not across cells.",
        "",
        "## Overall",
        "",
        tab[show].to_markdown(index=False, floatfmt=".3f"),
        "",
        f"## Factor levels whose interval excludes 0.05 ({len(flagged)} of {len(lev)} rows)",
        "",
        flagged[
            [
                "model",
                "metric",
                "factor",
                "level",
                "n_tail",
                "frac_below_q05",
                "frac_above_q95",
                "flag_lower",
                "flag_upper",
            ]
        ].to_markdown(index=False, floatfmt=".3f")
        if len(flagged)
        else "None.",
        "",
    ]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
