r"""Per-seed f0 within-seed spread from the interpolated peaks, and its checks.

Reads ``f0_interp/f0_interp_h{15,50,100}.npz`` (``f0_interpolate.py``) and the
``f_ratio`` rows of ``central_variability/within_per_seed.csv``. For every
(cell, seed) it recomputes \(\sigma_{\mathrm{within},j}\) of \(\log f_0^N\) from the
bin peak (must reproduce the published ``s_W``) and from the interpolated peak.

Writes, under ``figure_dir("chi_variables", "f0_interp")``:

- ``within_per_seed_f0_interp.csv`` — the ``f_ratio`` rows of
  ``within_per_seed.csv`` with ``s_W``/``s_W_sq``/``mu_j`` from the interpolated
  peak (``s_W_bin`` and ``mu_j_bin`` kept for comparison). This is the f0 target of
  the within-seed spread model.
- ``bin_vs_interp.csv`` — per height, Spearman rank agreement of the bin and the
  interpolated spread (cell medians, seeds, seeds inside a cell) and the shift of
  the cell means of \(\log f_0^N\) relative to \(\sigma_{\mathrm{between}}\).
- ``bin_vs_interp.md``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

_FULL = Path(__file__).resolve().parents[3]
_CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_FULL))
sys.path.insert(0, str(_CODE))

from _shared import FACTORS, WITHIN_PER_SEED_PATH  # noqa: E402
from config import figure_dir  # noqa: E402

HEIGHTS = (15.0, 50.0, 100.0)
VS1 = (100.0, 230.0, 360.0)
COV = (0.1, 0.2, 0.3)
RH = (10.0, 30.0, 50.0)
AHV = (1.0, 10.0, 50.0)
N_SEEDS = 100
LOG_STEP = float(np.log(100.0) / 999.0)
AGREE_RHO = 0.9  # cell-median rank agreement needed to model a height


def _seed_stats(ratio: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and population SD of log(ratio) across nodes, per row."""
    with np.errstate(divide="ignore", invalid="ignore"):
        y = np.where(np.isfinite(ratio) & (ratio > 0), np.log(ratio), np.nan)
    mu = np.nanmean(y, axis=1)
    sd = np.sqrt(np.nanmean((y - mu[:, None]) ** 2, axis=1))
    return mu, sd


def interp_table(out_dir: Path) -> pd.DataFrame:
    rows = []
    for h in HEIGHTS:
        z = np.load(out_dir / f"f0_interp_h{h:.0f}.npz")
        mu_b, sd_b = _seed_stats(z["f_ratio_bin"])
        mu_i, sd_i = _seed_stats(z["f_ratio"])
        idx = 0
        for vs1 in VS1:
            for cov in COV:
                for rh in RH:
                    for ahv in AHV:
                        for s in range(N_SEEDS):
                            rows.append(
                                (h, vs1, cov, rh, ahv, s + 1, mu_b[idx], sd_b[idx], mu_i[idx], sd_i[idx])
                            )
                            idx += 1
    return pd.DataFrame(
        rows,
        columns=["Height", "Vs1", "CoV", "rH", "aHV", "seed", "mu_j_bin", "s_W_bin", "mu_j_interp", "s_W_interp"],
    )


def _rho(a: np.ndarray, b: np.ndarray) -> float:
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return float(spearmanr(a, b).statistic)


def checks(tab: pd.DataFrame, sigma_between: pd.DataFrame) -> pd.DataFrame:
    keys = ["Vs1", "CoV", "rH", "aHV"]
    out = []
    for h, g in tab.groupby("Height", sort=True):
        cell = g.groupby(keys)
        med_b = cell["s_W_bin"].median()
        med_i = cell["s_W_interp"].median()
        within_cell = [_rho(c["s_W_bin"].to_numpy(), c["s_W_interp"].to_numpy()) for _, c in cell]
        shift = (cell["mu_j_interp"].mean() - cell["mu_j_bin"].mean()).abs()
        sb = sigma_between[sigma_between["Height"] == h].set_index(keys)["s_mu"]
        rel = (shift / sb.reindex(shift.index)).to_numpy()
        rho_cell = _rho(med_b.to_numpy(), med_i.to_numpy())
        out.append(
            {
                "Height": h,
                "rho_cell_median": rho_cell,
                "rho_seed": _rho(g["s_W_bin"].to_numpy(), g["s_W_interp"].to_numpy()),
                "rho_within_cell_median": float(np.nanmedian(within_cell)),
                "frac_zero_bin": float(np.mean(g["s_W_bin"] < 1e-10)),
                "frac_zero_interp": float(np.mean(g["s_W_interp"] < 1e-10)),
                "median_s_W_bin": float(g["s_W_bin"].median()),
                "median_s_W_interp": float(g["s_W_interp"].median()),
                "median_s_W_interp_over_step": float(g["s_W_interp"].median() / LOG_STEP),
                "max_mean_shift_over_sigma_between": float(np.nanmax(rel)),
                "median_mean_shift_over_sigma_between": float(np.nanmedian(rel)),
                "model": bool(rho_cell >= AGREE_RHO),
            }
        )
    return pd.DataFrame(out)


def main() -> None:
    out_dir = figure_dir("chi_variables", "f0_interp")
    tab = interp_table(out_dir)

    pub = pd.read_csv(WITHIN_PER_SEED_PATH)
    pub = pub[pub["metric"] == "f_ratio"].reset_index(drop=True)
    merged = pub.merge(tab, on=[*FACTORS, "seed"], how="left", validate="one_to_one")
    if merged["s_W_interp"].isna().any():
        raise ValueError("interpolated f0 table does not cover every published (cell, seed)")
    err = float(np.max(np.abs(merged["s_W_bin"] - merged["s_W"])))
    err_mu = float(np.max(np.abs(merged["mu_j_bin"] - merged["mu_j"])))
    print(f"bin peak vs published s_W: max |Δ| = {err:.2e}; mu_j: {err_mu:.2e}")
    if err > 1e-6 or err_mu > 1e-6:
        raise ValueError("bin-peak f0 does not reproduce the published within_per_seed f_ratio rows")

    cell_summary = pd.read_csv(WITHIN_PER_SEED_PATH.parent / "cell_summary.csv")
    sb = cell_summary[cell_summary["metric"] == "f_ratio"][[*FACTORS, "s_mu"]]
    chk = checks(merged, sb)
    chk.to_csv(out_dir / "bin_vs_interp.csv", index=False)

    keep = set(chk.loc[chk["model"], "Height"])
    target = merged.copy()
    target["s_W"] = target["s_W_interp"]
    target["s_W_sq"] = target["s_W_interp"] ** 2
    target["mu_j"] = target["mu_j_interp"]
    target["chi_geom_j"] = np.exp(target["mu_j_interp"])
    target = target[target["Height"].isin(keep)]
    cols = [*pub.columns, "s_W_bin", "mu_j_bin"]
    target[cols].to_csv(out_dir / "within_per_seed_f0_interp.csv", index=False)

    lines = [
        "# f0 within-seed spread: bin peak vs interpolated peak",
        "",
        f"Bin-peak spread reproduces published `s_W` (max |Δ| = {err:.1e}).",
        f"A height is modelled when the Spearman ρ of cell medians is ≥ {AGREE_RHO}.",
        r"Mean shift: |cell mean of interpolated − bin \(\log f_0^N\)| / \(\sigma_{\mathrm{between}}\).",
        "",
        chk.to_markdown(index=False, floatfmt=".4f"),
        "",
        f"Rows written to `within_per_seed_f0_interp.csv`: {len(target):,} "
        f"(heights {sorted(int(h) for h in keep)}).",
        "",
    ]
    (out_dir / "bin_vs_interp.md").write_text("\n".join(lines), encoding="utf-8")
    print(chk.to_string(index=False))
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
