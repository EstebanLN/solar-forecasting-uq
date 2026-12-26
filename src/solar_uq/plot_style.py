"""The one palette and plot format of every figure in the two articles.

Colours are Okabe & Ito's colour-blind-safe set. The TikZ diagrams use the same hex codes, defined
as cInput, cSpatial, cGraph, cTemporal, cOutput and cMuted in docs/articles/*/main.tex: change a colour
here and there together. Each figure colours one kind of thing (models, UQ methods or sites) and
carries a legend, so a hue may mean a model in one figure and a method in another.
"""
from __future__ import annotations

import matplotlib.pyplot as plt

OKABE_ITO = {
    "blue": "#0072B2", "vermillion": "#D55E00", "green": "#009E73", "orange": "#E69F00",
    "sky": "#56B4E9", "purple": "#CC79A7", "yellow": "#F0E442", "black": "#000000",
}
GREY, INK, GRID = "#999999", "#333333", "#E5E5E5"

# LaTeX names of the diagram colours (main.tex)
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
    "Surface only": OKABE_ITO["black"],
}

METHOD = {"Deep ensemble": OKABE_ITO["blue"], "MultiSWAG": OKABE_ITO["green"],
          "SGLD": OKABE_ITO["vermillion"], "Reference": GREY}

SITE = {"elpaso": OKABE_ITO["blue"], "uniandes": OKABE_ITO["vermillion"]}
SITE_LABEL = {"elpaso": "El Paso", "uniandes": "Uniandes"}

RC = {
    "font.family": "serif", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
}
FULL_WIDTH_IN = 7.0      # two-column figure* in the Elsevier cas template
COLUMN_WIDTH_IN = 3.4


def apply() -> None:
    plt.rcParams.update(RC)


def style_axes(ax) -> None:
    ax.grid(color=GRID, lw=0.5)
    ax.set_axisbelow(True)
