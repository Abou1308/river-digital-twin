"""Colours, fonts and axis styles shared by every chart on the dashboard."""

from __future__ import annotations

from rdt.quality import LAND_CLASSES, WATER_CLASSES

FONT = "Roboto, system-ui, -apple-system, 'Segoe UI', Arial, sans-serif"

# --- text and lines -------------------------------------------------------------------------------
INK = "#14273a"                 # main text
MUTED = "#4a6178"               # secondary text
GREY = "#9e9e9e"                # "no estimate yet"
TWIN_BLUE = "#2a5d8f"           # the twin's estimate
TWIN_BAND = "rgba(92,143,191,0.25)"     # the twin's 90% range
REFERENCE_GREY = "#888"         # the reference model and class-limit lines
DAY_MARKER = "#d9480f"          # vertical line at the viewed day

# --- quality classes, best -> worst (Rbk 2022 class names) ----------------------------------------
WATER_CLASS_COLOURS = dict(zip(WATER_CLASSES, ("#2e7d32", "#f2b705", "#e8730c", "#6d3b1f")))
LAND_CLASS_COLOURS = dict(zip(LAND_CLASSES, ("#2e7d32", "#8bbf3f", "#f2b705", "#e8730c", "#6d3b1f")))
LIGHT_CLASS_COLOURS = {"#f2b705", "#8bbf3f"}        # segments light enough to need dark text
# Pale versions of the water-bed class colours: background zones of the limit meter.
ZONE_TINTS = dict(zip(WATER_CLASSES, ("#dcefdd", "#fcefc2", "#fbdcc2", "#e3d3c6")))

# --- "is this use allowed?" verdicts ----------------------------------------------------------------
VERDICT_COLOURS = {"likely": "#2e7d32", "uncertain": "#f2b705", "unlikely": "#c62828"}

# One colour per sensor kind, distinct from the metal estimate (blue) and lab points (black).
SENSOR_COLOURS = {"discharge": "#0e8f8f", "turbidity": "#c97a14", "spm_daily": "#8b4fa8"}

# --- plotly layout pieces -------------------------------------------------------------------------
AXIS = {"showline": True, "mirror": True, "linecolor": "#7d93a8", "linewidth": 1, "gridcolor": "#e3ebf3",
        "zeroline": False, "ticks": "outside", "tickcolor": "#7d93a8"}
THEME = {"font": {"family": FONT, "size": 12, "color": INK}, "paper_bgcolor": "#ffffff",
         "plot_bgcolor": "#f7fafd", "hoverlabel": {"font": {"family": FONT}}}
