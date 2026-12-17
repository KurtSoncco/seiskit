"""Figure style for the Sobol spatial campaign.

Type size and line weight match the full paper. Scripts under ``figures/``
write PNG into ``figures/<topic>/`` here and, when the mount is writable,
into Box ``Statistical Analysis/Spatial/figures/<topic>/``.
"""

from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path

SPATIAL_ROOT = Path(__file__).resolve().parent
_FULL_PAPER_CONFIG = SPATIAL_ROOT.parent / "full_paper" / "config.py"
_spec = importlib.util.spec_from_file_location("full_paper_config", _FULL_PAPER_CONFIG)
if _spec is None or _spec.loader is None:
    raise ImportError(f"cannot load {_FULL_PAPER_CONFIG}")
_full = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_full)

TOL_BRIGHT = _full.TOL_BRIGHT
add_panel_label = _full.add_panel_label
apply_full_paper_style = _full.apply_full_paper_style
figsize = _full.figsize
PNG_DPI = 200


def save_figure(fig, stem: str, *, out_dir: Path, **kwargs):
    """Save a PNG. The full-paper helper defaults to PDF."""
    kwargs.pop("formats", None)
    return _full.save_figure(fig, stem, out_dir=out_dir, formats=("png",), dpi=PNG_DPI, **kwargs)

BOX_FIGURES = Path(
    "/mnt/box/GIG Lab - UC Berkeley/Projects/Statistical Analysis/Spatial/figures"
)
LOCAL_FIGURES = SPATIAL_ROOT / "figures"


def figure_dir(topic: str) -> Path:
    path = LOCAL_FIGURES / topic
    path.mkdir(parents=True, exist_ok=True)
    return path


def publish(written: list[Path]) -> None:
    """Copy saved figures to the Box Spatial folder when that mount accepts writes."""
    for path in written:
        dest_dir = BOX_FIGURES / path.parent.name
        try:
            dest_dir.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest_dir / path.name)
        except OSError as exc:
            print(f"Box copy skipped for {path.name}: {exc}")
            return
        print(f"Copied {path.name} to {dest_dir}")
