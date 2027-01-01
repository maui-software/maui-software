"""The look of maui: the design tokens, and what the code makes of them.

DESIGN.md explains the rules. The values are in ``maui/data/design``.
"""

import json
from pathlib import Path
from typing import Any

# The package is always a directory: matplotlib and plotly also need it.
_DIRECTORY = Path(__file__).parent / "data" / "design"
_TOKENS = json.loads((_DIRECTORY / "tokens.json").read_text(encoding="utf-8"))


def _values(group: str) -> dict[str, Any]:
    """Return the tokens of a group: name to value."""
    tokens = _TOKENS[group].items()
    return {name: token["$value"] for name, token in tokens if name[0] != "$"}


#: The maui logo in white, for a navy background.
LOGO = _DIRECTORY / "logo_white.svg"
COLORS: dict[str, str] = _values("color")
#: The colors of the categories of a plot, always in this order.
CHART_COLORS: tuple[str, ...] = tuple(_values("chart").values())
#: The four brand colors, in the order of the letterhead.
STRIPE = tuple(COLORS[name] for name in ("navy", "blue", "olive", "lime"))


def read_css() -> str:
    """Return the style sheet of the HTML pages, to put inside ``<style>``.

    Returns
    -------
    str
        The tokens and the components.
    """
    files = ("tokens.css", "page.css")
    return "".join((_DIRECTORY / name).read_text(encoding="utf-8") for name in files)


def read_js() -> str:
    """Return the script of the HTML pages, to put at the end of the body.

    Returns
    -------
    str
        The JavaScript code.
    """
    return (_DIRECTORY / "page.js").read_text(encoding="utf-8")


def plot_layout() -> dict[str, Any]:
    """Return the plotly layout of maui.

    The title of the plot goes outside it, as text of the page, so that it wraps on
    a narrow screen. The legend is above the plot, to leave it the whole width.

    Returns
    -------
    dict[str, Any]
        The arguments of ``plotly.graph_objects.Figure.update_layout``.
    """
    axis = {"automargin": True, "zeroline": False}
    return {
        "template": "plotly_white",
        "title": {"text": None},
        "font": {
            "family": ", ".join(_values("font")["family"]),
            "color": COLORS["text"],
            "size": 12,
        },
        "colorway": CHART_COLORS,
        "margin": {"l": 48, "r": 8, "t": 16, "b": 40},
        "legend": {
            # The title of the plot already names the column.
            "title": {"text": None},
            "orientation": "h",
            "x": 0,
            "xanchor": "left",
            "y": 1.02,
            "yanchor": "bottom",
        },
        "xaxis": axis | {"showgrid": False, "linecolor": COLORS["line"]},
        "yaxis": axis | {"gridcolor": COLORS["grid"]},
    }
