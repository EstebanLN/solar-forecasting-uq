"""The one palette and plot format of every figure in the two articles.

Colours are Okabe & Ito's colour-blind-safe set. The TikZ diagrams use the same hex codes, defined
as cInput, cSpatial, cGraph, cTemporal, cOutput and cMuted in docs/articles/diagram_style.tex: change a
colour here and there together. The type follows the Elsevier cas template, which sets the contents of
every figure in its sans serif (Computer Modern Sans, here its Latin Modern cut) at 9 pt, with STIX
for mathematics. Each figure colours one kind of thing (models, UQ methods or sites) and
carries a legend, so a hue may mean a model in one figure and a method in another.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager

from solar_uq import paths

OKABE_ITO = {
    "blue": "#0072B2", "vermillion": "#D55E00", "green": "#009E73", "orange": "#E69F00",
    "sky": "#56B4E9", "purple": "#CC79A7", "yellow": "#F0E442", "black": "#000000",
}
GREY, INK, GRID = "#999999", "#333333", "#E5E5E5"

# LaTeX names of the diagram colours (diagram_style.tex)
ROLE = {"cInput": OKABE_ITO["blue"], "cSpatial": OKABE_ITO["purple"], "cGraph": OKABE_ITO["orange"],
        "cTemporal": OKABE_ITO["green"], "cOutput": OKABE_ITO["vermillion"], "cMuted": GREY}

MODEL = {
    "Persistence": GREY,
    "SARIMA": OKABE_ITO["orange"],
    "FlatMLP": OKABE_ITO["green"],
    "ResNet-LSTM": OKABE_ITO["blue"],
    "GraphSAGE-LSTM": OKABE_ITO["vermillion"],
    "ConvGraph-LSTM": OKABE_ITO["sky"],
    "Fusion ResNet-LSTM": OKABE_ITO["purple"],
    "Fusion GraphSAGE-LSTM": OKABE_ITO["yellow"],      # draw with an INK edge: yellow is faint on white
    "Surface-only LSTM": OKABE_ITO["black"],
    "Surface-only MLP": "#666666",
}

METHOD = {"Deep ensemble": OKABE_ITO["blue"], "MultiSWAG": OKABE_ITO["green"],
          "SGLD": OKABE_ITO["vermillion"], "Reference": GREY}

SITE = {"elpaso": OKABE_ITO["blue"], "uniandes": OKABE_ITO["vermillion"]}
SITE_LABEL = {"elpaso": "El Paso", "uniandes": "Uniandes"}

RC = {
    "font.family": "sans-serif", "font.sans-serif": ["Latin Modern Sans"], "mathtext.fontset": "stix",
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
}
FULL_WIDTH_IN = 6.48     # \textwidth of the cas-sc template (468 pt), so a figure is placed at 9 pt unscaled
LATIN_MODERN_SANS = ("lmsans10-regular.otf", "lmsans10-bold.otf", "lmsans10-oblique.otf")


def _register_latin_modern_sans() -> None:
    """Linux finds the font through fontconfig; a MiKTeX or TeX Live install is found through kpsewhich."""
    if any(f.name == "Latin Modern Sans" for f in font_manager.fontManager.ttflist) or not shutil.which("kpsewhich"):
        return
    found = subprocess.run(["kpsewhich", LATIN_MODERN_SANS[0]], capture_output=True, text=True).stdout.strip()
    if found:
        for name in LATIN_MODERN_SANS:
            font_manager.fontManager.addfont(str(Path(found).with_name(name)))


def apply() -> None:
    _register_latin_modern_sans()
    plt.rcParams.update(RC)


def save(fig, name: str) -> None:
    folder = paths.RUNS / "figures" if paths.REHEARSAL else paths.FIGURES
    folder.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(folder / f"{name}.{ext}")
    plt.close(fig)
    print(f"saved {paths.rel(folder / name)}.pdf and .png", flush=True)


def style_axes(ax) -> None:
    ax.grid(color=GRID, lw=0.5)
    ax.set_axisbelow(True)
