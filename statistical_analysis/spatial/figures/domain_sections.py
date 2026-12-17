"""Cross-sections of the gate column with a 500 m buffer and a 200 m buffer.

Sobol point 23, random-field seed 23. That is the seed the pad solves used,
so both sections are the same soil the surface comparison was run on.
The campaign's 150 seeds are a different stream.

x = 0 is the west end of the 2000 m variable zone. Absorbing wings are the
repeated edge columns outside that zone. The vertical scale is exaggerated.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import (  # noqa: E402
    add_panel_label,
    apply_full_paper_style,
    figsize,
    figure_dir,
    publish,
    save_figure,
)

from seiskit.gaussian_field import _extend_profile, _generate_vs_variability_field  # noqa: E402
from seiskit.plot_config import get_crameri_cmap  # noqa: E402

apply_full_paper_style(auto_format=False, frame="open", grid=False)

# Point 23, the values stored on the gate timing files.
VS1 = 164.11181541402712
H = 95.15009343158454
COV = 0.1591707941144705
RH = 81.05500854551792
AHV = 26.528408959787928
VS2 = 1049.1750357007936
SEED = 23
DX = 1.0
BEDROCK_M = 10.0
LX_VAR = 2000.0
BUFFERS = (500.0, 200.0)


def _section(bc_width: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    layer_1 = int(H / DX)
    layer_2 = int(BEDROCK_M / DX)
    lz = (layer_1 + layer_2) * DX
    vs_1d = np.array([VS1] * layer_1 + [VS2] * layer_2)
    vs_var, _, z, _, _ = _generate_vs_variability_field(
        vs_1d,
        LX_VAR,
        lz,
        DX,
        DX,
        RH,
        AHV,
        COV,
        seed=SEED,
        dz_1D=DX,
        interlayer_seed=14,
        interlayer_amplitude=0.0,
    )
    lx = LX_VAR + 2.0 * bc_width
    vs_ext, x_total = _extend_profile(vs_var, Lx=lx, dx=DX)
    # Cell centers measured from the west end of the variable zone.
    x = x_total - bc_width
    return vs_ext, x, z


def main() -> None:
    sections = [_section(bc) for bc in BUFFERS]
    vmin = min(float(field.min()) for field, _, _ in sections)
    vmax = max(float(field.max()) for field, _, _ in sections)
    cmap = get_crameri_cmap("batlow")
    fig, axes = plt.subplots(2, 1, figsize=figsize(4.8), sharex=True)
    image = None
    for ax, bc, (field, x, z) in zip(axes, BUFFERS, sections):
        # Row 0 is the free surface and the last row is bedrock at the base.
        # Flip so elevation 0 is the base.
        lz = float(z[-1] + DX / 2)
        extent = (
            float(x[0] - DX / 2),
            float(x[-1] + DX / 2),
            0.0,
            lz,
        )
        image = ax.imshow(
            field[::-1, :],
            origin="lower",
            extent=extent,
            aspect="auto",
            cmap=cmap,
            norm=LogNorm(vmin=vmin, vmax=vmax),
            interpolation="nearest",
        )
        for edge in (0.0, LX_VAR):
            ax.axvline(edge, color="white", linewidth=0.6, linestyle="--")
        ax.set_ylabel("Elevation (m)")
        add_panel_label(ax, 0 if bc == 500.0 else 1, x=0.01, y=0.97)
        ax.text(
            LX_VAR / 2.0,
            lz - 6.0,
            f"{bc:.0f} m buffer",
            ha="center",
            va="top",
            color="white",
            fontsize=8,
        )
    axes[-1].set_xlabel("Distance from the west end of the variable zone (m)")
    axes[-1].set_xlim(-500.0, LX_VAR + 500.0)
    fig.subplots_adjust(left=0.10, right=0.88, bottom=0.14, top=0.96, hspace=0.18)
    cax = fig.add_axes((0.90, 0.14, 0.018, 0.78))
    bar = fig.colorbar(image, cax=cax)
    bar.set_label(r"$V_S$ (m/s)")
    fig.text(0.10, 0.02, "Vertical scale exaggerated. Dashed lines bound the 2000 m variable zone.", fontsize=8)
    written = save_figure(fig, "domain_sections", out_dir=figure_dir("sections"))
    publish(written)
    plt.close(fig)


if __name__ == "__main__":
    main()
