"""Diagnose the thickness-driven within/between variance crossover.

The analysis is deliberately descriptive.  It combines four checks:

1. H × Vs1 medians of the published variance components for all five metrics.
2. The same f0 decomposition after sub-bin parabolic peak interpolation.
3. Representative spatial profiles at the central design cell.
4. Competing-peak diagnostics from the stored transfer-function spectra.

Writes CSV, Markdown, and PDF outputs under
``figure_dir("chi_variables", "height_crossover")``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_FULL = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_FULL))

from config import (  # noqa: E402
    BOX_ROOT,
    DATA_LINEWIDTH,
    LABEL_FONTSIZE,
    TICK_LABELSIZE,
    apply_full_paper_style,
    figure_dir,
    metric_color,
    metric_label,
    save_figure,
)

apply_full_paper_style(auto_format=True, frame="open", grid=False)

METRICS = ("f_ratio", "abs_TF_ratio", "PGA_ratio", "PSA_ratio", "Ia_ratio")
HEIGHTS = (15.0, 50.0, 100.0)
VS1_LEVELS = (100.0, 230.0, 360.0)
COV_LEVELS = (0.1, 0.2, 0.3)
RH_LEVELS = (10.0, 30.0, 50.0)
AHV_LEVELS = (1.0, 10.0, 50.0)
N_SEEDS = 100
N_NODES = 101

BASE = {"Vs1": 230.0, "CoV": 0.2, "rH": 30.0, "aHV": 10.0}
FACTORS = ("Vs1", "Height", "CoV", "rH", "aHV")
DATA_PATH = BOX_ROOT / "peak_analysis" / "join_master.h5"
CELL_SUMMARY = figure_dir("chi_variables", "central_variability") / "cell_summary.csv"
F0_INTERP_DIR = figure_dir("chi_variables", "f0_interp")
OUT = figure_dir("chi_variables", "height_crossover")

BOX = BOX_ROOT.parent
COMPONENT_COLS = ("s_W_bar", "s_mu", "s_total")
COMPONENT_NAMES = {
    "s_W_bar": r"$\sigma_{\mathrm{within}}$",
    "s_mu": r"$\sigma_{\mathrm{between}}$",
    "s_total": r"$\sigma$",
}
COMPONENT_STYLES = {
    "s_W_bar": {"ls": "-", "marker": "o"},
    "s_mu": {"ls": ":", "marker": "s"},
    "s_total": {"ls": "--", "marker": "D"},
}


def published_h_vs1() -> pd.DataFrame:
    """Median components over CoV × rH × aHV at each H × Vs1."""
    df = pd.read_csv(CELL_SUMMARY)
    out = (
        df.groupby(["metric", "Height", "Vs1"], as_index=False)[list(COMPONENT_COLS)]
        .median()
        .sort_values(["metric", "Vs1", "Height"])
    )
    out["ratio_between_within"] = out["s_mu"] / out["s_W_bar"]
    out["frac_between"] = out["s_mu"] ** 2 / out["s_total"] ** 2
    out["f0_1d_hz"] = out["Vs1"] / (4.0 * out["Height"])
    out["duration_s"] = np.where(out["f0_1d_hz"] < 1.0, 50.0, 30.0)
    out["damping_control_hz"] = np.minimum(out["f0_1d_hz"], 3.0)
    return out


def _components(ratio: np.ndarray) -> tuple[float, float, float]:
    """Variance components of a seed × node positive-ratio matrix."""
    with np.errstate(divide="ignore", invalid="ignore"):
        y = np.where(np.isfinite(ratio) & (ratio > 0), np.log(ratio), np.nan)
    mu_j = np.nanmean(y, axis=1)
    s2_w = float(np.nanmean(np.nanvar(y, axis=1, ddof=0)))
    s2_b = float(np.nanvar(mu_j, ddof=0))
    s2_t = float(np.nanvar(y, ddof=0))
    return np.sqrt(s2_w), np.sqrt(s2_b), np.sqrt(s2_t)


def interpolated_f0_h_vs1() -> pd.DataFrame:
    """Per-cell and H × Vs1 summaries using interpolated rather than bin f0."""
    rows: list[dict[str, float]] = []
    for h in HEIGHTS:
        with np.load(F0_INTERP_DIR / f"f0_interp_h{h:.0f}.npz") as z:
            ratio_bin = z["f_ratio_bin"]
            ratio_interp = z["f_ratio"]
        cell = 0
        for vs1 in VS1_LEVELS:
            for cov in COV_LEVELS:
                for rh in RH_LEVELS:
                    for ahv in AHV_LEVELS:
                        sl = slice(cell * N_SEEDS, (cell + 1) * N_SEEDS)
                        for method, ratio in (("bin", ratio_bin[sl]), ("interp", ratio_interp[sl])):
                            sw, sb, st = _components(ratio)
                            rows.append(
                                {
                                    "Height": h,
                                    "Vs1": vs1,
                                    "CoV": cov,
                                    "rH": rh,
                                    "aHV": ahv,
                                    "method": method,
                                    "s_W_bar": sw,
                                    "s_mu": sb,
                                    "s_total": st,
                                }
                            )
                        cell += 1
    cells = pd.DataFrame(rows)
    summary = (
        cells.groupby(["method", "Height", "Vs1"], as_index=False)[list(COMPONENT_COLS)]
        .median()
        .sort_values(["method", "Vs1", "Height"])
    )
    summary["ratio_between_within"] = summary["s_mu"] / summary["s_W_bar"]
    summary["frac_between"] = summary["s_mu"] ** 2 / summary["s_total"] ** 2
    cells.to_csv(OUT / "f0_interp_components_by_cell.csv", index=False)
    return summary


def load_base_profiles() -> pd.DataFrame:
    """Load f0 and |TF| ratios at the central Vs1/CoV/rH/aHV cell."""
    cols = [*FACTORS, "channel", "seed", "f_ratio", "abs_TF_ratio"]
    with h5py.File(DATA_PATH, "r") as f:
        g = f["master"]
        data = {c: g[c][:] for c in cols}
    df = pd.DataFrame(data).rename(columns={"channel": "node"})
    mask = np.ones(len(df), dtype=bool)
    for key, value in BASE.items():
        mask &= np.isclose(df[key].to_numpy(dtype=float), value)
    return df.loc[mask].copy()


def representative_profiles(df: pd.DataFrame) -> pd.DataFrame:
    """Select the seed nearest the median within-seed spread at each H/metric."""
    rows: list[dict[str, float]] = []
    for h in HEIGHTS:
        hdf = df[np.isclose(df["Height"], h)]
        for metric in ("f_ratio", "abs_TF_ratio"):
            pivot = hdf.pivot(index="seed", columns="node", values=metric)
            arr = pivot.to_numpy(dtype=float)
            with np.errstate(divide="ignore", invalid="ignore"):
                y = np.where(np.isfinite(arr) & (arr > 0), np.log(arr), np.nan)
            means = np.nanmean(y, axis=1)
            spreads = np.nanstd(y, axis=1, ddof=0)
            target = float(np.nanmedian(spreads))
            k = int(np.nanargmin(np.abs(spreads - target)))
            for node, value in zip(pivot.columns.to_numpy(), y[k] - means[k]):
                rows.append(
                    {
                        "Height": h,
                        "metric": metric,
                        "seed": float(pivot.index[k]),
                        "node": float(node),
                        "log_residual": float(value),
                        "seed_log_mean": float(means[k]),
                        "seed_log_sd": float(spreads[k]),
                    }
                )
    return pd.DataFrame(rows)


def _tf_dir(h: float) -> Path:
    return BOX / f"h={h:.0f}" / "transfer_function_results"


def _frequency(h: float) -> np.ndarray:
    d = _tf_dir(h)
    path = d / "freq.npz"
    if path.exists():
        return np.asarray(np.load(path)["freq"], dtype=float)
    return np.asarray(np.load(d / "tf_geomean.npz")["freq"], dtype=float)


def _base_cell_index(vs1: float) -> int:
    """Cell order is Vs1, CoV, rH, aHV, matching f0_interpolate.py."""
    iv = VS1_LEVELS.index(vs1)
    ic = COV_LEVELS.index(BASE["CoV"])
    ir = RH_LEVELS.index(BASE["rH"])
    ia = AHV_LEVELS.index(BASE["aHV"])
    return iv * 27 + ic * 9 + ir * 3 + ia


def peak_competition() -> pd.DataFrame:
    """Check for competing local maxima in the central cell spectra."""
    rows = []
    for h in HEIGHTS:
        freq = _frequency(h)
        tf = np.load(_tf_dir(h) / "tf_per_sample.npy", mmap_mode="r")
        for vs1 in VS1_LEVELS:
            cell = _base_cell_index(vs1)
            sl = slice(cell * N_SEEDS, (cell + 1) * N_SEEDS)
            amp = np.asarray(tf[sl], dtype=np.float32)
            fref = vs1 / (4.0 * h)
            ii = np.flatnonzero((freq >= 0.6 * fref) & (freq <= 1.4 * fref))
            sub = amp[:, :, ii]
            local = (sub[:, :, 1:-1] > sub[:, :, :-2]) & (sub[:, :, 1:-1] >= sub[:, :, 2:])
            local_amp = np.where(local, sub[:, :, 1:-1], -np.inf)
            n_local = local.sum(axis=-1)
            top_two = np.partition(local_amp, -2, axis=-1)[:, :, -2:]
            first = top_two[:, :, 1]
            second = top_two[:, :, 0]
            with np.errstate(divide="ignore", invalid="ignore"):
                competition = np.where((n_local >= 2) & (first > 0), second / first, np.nan)
            selected = ii[np.argmax(sub, axis=-1)]
            selected_log_sd = np.std(np.log(freq[selected]), axis=1, ddof=0)
            rows.append(
                {
                    "Height": h,
                    "Vs1": vs1,
                    "f0_1d_hz": fref,
                    "duration_s": 50.0 if fref < 1.0 else 30.0,
                    "damping_control_hz": min(fref, 3.0),
                    "frac_spectra_multiple_local_peaks": float(np.mean(n_local >= 2)),
                    "median_second_over_first": float(np.nanmedian(competition)),
                    "frac_spectra_second_within_5pct": float(np.nanmean(competition >= 0.95)),
                    "median_seed_selected_logf_sd": float(np.median(selected_log_sd)),
                }
            )
    return pd.DataFrame(rows)


def plot_components(tab: pd.DataFrame) -> None:
    fig, axes = plt.subplots(
        len(METRICS),
        len(VS1_LEVELS),
        figsize=(7.0, 6.4),
        sharex=True,
        sharey="row",
    )
    fig.subplots_adjust(left=0.10, right=0.99, bottom=0.08, top=0.95, wspace=0.10, hspace=0.16)
    x = np.arange(len(HEIGHTS))
    for r, metric in enumerate(METRICS):
        for c, vs1 in enumerate(VS1_LEVELS):
            ax = axes[r, c]
            sub = tab[(tab["metric"] == metric) & np.isclose(tab["Vs1"], vs1)].set_index("Height")
            for col in COMPONENT_COLS:
                style = COMPONENT_STYLES[col]
                ax.plot(
                    x,
                    sub.loc[list(HEIGHTS), col],
                    color=metric_color(metric),
                    lw=DATA_LINEWIDTH,
                    markersize=3.5,
                    label=COMPONENT_NAMES[col],
                    **style,
                )
            ax.grid(axis="y", alpha=0.18, lw=0.5)
            if r == 0:
                ax.set_title(rf"$V_{{s1}}={vs1:.0f}$ m/s", fontsize=LABEL_FONTSIZE)
            if c == 0:
                ax.set_ylabel(metric_label(metric, log=True), fontsize=LABEL_FONTSIZE)
            else:
                ax.tick_params(labelleft=False)
            if r == len(METRICS) - 1:
                ax.set_xticks(x, [f"{h:.0f}" for h in HEIGHTS])
                ax.set_xlabel(r"$H$ (m)", fontsize=LABEL_FONTSIZE)
            else:
                ax.tick_params(labelbottom=False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=TICK_LABELSIZE, frameon=False)
    save_figure(fig, "components_by_H_Vs1", out_dir=OUT)
    plt.close(fig)


def plot_profiles(profiles: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 4.5), sharex=True)
    colors = {15.0: "#4477AA", 50.0: "#228833", 100.0: "#EE6677"}
    for ax, metric in zip(axes, ("f_ratio", "abs_TF_ratio")):
        sub = profiles[profiles["metric"] == metric]
        for h in HEIGHTS:
            s = sub[np.isclose(sub["Height"], h)].sort_values("node")
            seed = int(s["seed"].iloc[0])
            sd = float(s["seed_log_sd"].iloc[0])
            ax.plot(
                s["node"],
                s["log_residual"],
                color=colors[h],
                lw=DATA_LINEWIDTH,
                label=rf"$H={h:.0f}$ m (seed {seed}, $\sigma_{{\mathrm{{within}},j}}={sd:.3f}$)",
            )
        ax.axhline(0.0, color="0.55", lw=0.5)
        ax.grid(axis="y", alpha=0.18, lw=0.5)
        ax.set_ylabel(
            metric_label(metric, log=True) + "\nminus seed mean",
            fontsize=LABEL_FONTSIZE,
        )
        ax.legend(loc="upper right", fontsize=TICK_LABELSIZE, frameon=False)
    axes[-1].set_xlabel("Surface node", fontsize=LABEL_FONTSIZE)
    fig.subplots_adjust(left=0.13, right=0.99, bottom=0.11, top=0.98, hspace=0.18)
    save_figure(fig, "representative_centered_profiles", out_dir=OUT)
    plt.close(fig)


def write_summary(
    published: pd.DataFrame,
    interp: pd.DataFrame,
    peaks: pd.DataFrame,
    profiles: pd.DataFrame,
) -> None:
    freq = published[published["metric"].isin(("f_ratio", "abs_TF_ratio"))].copy()
    amp = published[published["metric"].isin(("PGA_ratio", "PSA_ratio", "Ia_ratio"))].copy()
    h50_same_protocol = freq[
        (freq["Height"] == 50.0) & (freq["Vs1"].isin((230.0, 360.0)))
    ]
    near_matched_frequency = freq[
        ((freq["Height"] == 15.0) & (freq["Vs1"] == 100.0))
        | ((freq["Height"] == 50.0) & (freq["Vs1"] == 360.0))
    ]
    competition_min = 100.0 * peaks["frac_spectra_second_within_5pct"].min()
    competition_max = 100.0 * peaks["frac_spectra_second_within_5pct"].max()
    selected_h15 = peaks.loc[peaks["Height"] == 15.0, "median_seed_selected_logf_sd"]
    selected_h50 = peaks.loc[peaks["Height"] == 50.0, "median_seed_selected_logf_sd"]
    lines = [
        "# Thickness-driven variance crossover",
        "",
        "All components are population SDs of `log(χ)` for the 200 m footprint. "
        "H × Vs1 entries are medians over CoV × r_h × a_hv.",
        "",
        "## Main findings",
        "",
        "1. **The crossover is not caused by the f0 frequency-bin floor.** "
        "Sub-bin interpolation removes all exactly zero within-seed spreads, yet the "
        "H=15 → 50 collapse remains.",
        "2. **The crossover is not caused solely by the 30 s/50 s duration switch.** "
        "At H=50, the Vs1=230 and 360 m/s cases retain the 30 s protocol used by all H=15 cases, "
        "but are already between-dominated.",
        "3. **A near-frequency-matched contrast also retains the crossover.** "
        "H=15, Vs1=100 m/s (f0=1.67 Hz) and H=50, Vs1=360 m/s (f0=1.80 Hz) both use "
        "30 s records and nearly the same first damping-control frequency, yet their variance "
        "partitions differ strongly. This does not isolate H from Vs1, but rules out an explanation "
        "based only on nominal f0 or the duration threshold.",
        "4. **Thickness acts selectively.** The sharp crossover belongs to f0 and |TF|; "
        "the amplitude measures generally retain within-seed dominance.",
        "5. **Near-degenerate peak competition is uncommon.** Only "
        f"{competition_min:.2f}–{competition_max:.2f}% of spectra have a second local maximum "
        "within 5% of the selected peak. The median within-seed SD of the selected log-frequency "
        f"falls from {selected_h15.min():.3f}–{selected_h15.max():.3f} at H=15 m to "
        f"{selected_h50.min():.3f}–{selected_h50.max():.3f} at H=50 m. This favors lateral "
        "stabilization of one fundamental peak over widespread switching between equally strong peaks.",
        "",
        "## Same-protocol H=50 frequency cases",
        "",
        h50_same_protocol[
            [
                "metric",
                "Height",
                "Vs1",
                "f0_1d_hz",
                "duration_s",
                "damping_control_hz",
                "s_W_bar",
                "s_mu",
                "ratio_between_within",
            ]
        ].to_markdown(index=False, floatfmt=".4f"),
        "",
        "## Near-matched nominal-frequency contrast",
        "",
        near_matched_frequency[
            [
                "metric",
                "Height",
                "Vs1",
                "f0_1d_hz",
                "duration_s",
                "damping_control_hz",
                "s_W_bar",
                "s_mu",
                "ratio_between_within",
            ]
        ].to_markdown(index=False, floatfmt=".4f"),
        "",
        "## Interpolated f0",
        "",
        interp.to_markdown(index=False, floatfmt=".5f"),
        "",
        "## Published H × Vs1 components",
        "",
        published.to_markdown(index=False, floatfmt=".5f"),
        "",
        "## Peak competition",
        "",
        peaks.to_markdown(index=False, floatfmt=".5f"),
        "",
        "## Representative profiles",
        "",
        profiles.groupby(["Height", "metric", "seed"], as_index=False)["seed_log_sd"]
        .first()
        .to_markdown(index=False, floatfmt=".5f"),
        "",
        "## Interpretation",
        "",
        "The combined evidence is consistent with a transition from laterally varying local resonance "
        "at H=15 m to a footprint-coherent resonance shift at H≥50 m. Because near-degenerate "
        "secondary peaks are uncommon, the transition is better described as lateral stabilization "
        "of the fundamental resonance than as widespread switching between competing modes.",
        "",
        "For comparison, the median between/within ratios of the amplitude measures span "
        f"{amp['ratio_between_within'].min():.2f}–{amp['ratio_between_within'].max():.2f} "
        "over H × Vs1 and therefore should not be described as undergoing the same strong crossover.",
        "",
    ]
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    published = published_h_vs1()
    published.to_csv(OUT / "components_by_H_Vs1.csv", index=False)

    interp = interpolated_f0_h_vs1()
    interp.to_csv(OUT / "f0_bin_vs_interp_by_H_Vs1.csv", index=False)

    profiles = representative_profiles(load_base_profiles())
    profiles.to_csv(OUT / "representative_profiles.csv", index=False)

    peaks = peak_competition()
    peaks.to_csv(OUT / "peak_competition.csv", index=False)

    plot_components(published)
    plot_profiles(profiles)
    write_summary(published, interp, peaks, profiles)
    print(f"Wrote crossover diagnostics to {OUT}")


if __name__ == "__main__":
    main()
