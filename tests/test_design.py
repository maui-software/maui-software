"""Tests of the design tokens, which DESIGN.md explains."""

import json
import re
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

from maui._design import CHART_COLORS, COLORS, STRIPE, read_css

DESIGN = Path("maui/data/design")
# How people with each type of color blindness see linear RGB (Machado et al., 2009).
COLOR_BLINDNESS = {
    "protanopia": [
        [0.152286, 1.052583, -0.204868],
        [0.114503, 0.786281, 0.099216],
        [-0.003882, -0.048116, 1.051998],
    ],
    "deuteranopia": [
        [0.367322, 0.860646, -0.227968],
        [0.280085, 0.672501, 0.047413],
        [-0.011820, 0.042940, 0.968881],
    ],
}


def _linear(color):
    """Return the linear RGB values of a color such as "#1b407f"."""
    rgb = np.array([int(color[i : i + 2], 16) for i in (1, 3, 5)]) / 255
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def _contrast(color, other):
    """Return the contrast ratio of two colors, as WCAG defines it."""
    weights = [0.2126, 0.7152, 0.0722]
    low, high = sorted(float(_linear(c) @ weights) for c in (color, other))
    return (high + 0.05) / (low + 0.05)


def _oklab(rgb):
    """Return linear RGB in OKLab, where distances follow what people see."""
    lms = np.array(
        [
            [0.4122214708, 0.5363325363, 0.0514459929],
            [0.2119034982, 0.6806995451, 0.1073969566],
            [0.0883024619, 0.2817188376, 0.6299787005],
        ]
    ) @ np.clip(rgb, 0, 1)
    return np.array(
        [
            [0.2104542553, 0.7936177850, -0.0040720468],
            [1.9779984951, -2.4285922050, 0.4505937099],
            [0.0259040371, 0.7827717662, -0.8086757660],
        ]
    ) @ np.cbrt(lms)


def test_brand_colors():
    """The brand colors are the ones of the letterhead, in its order."""
    assert STRIPE == ("#1b407f", "#1b76db", "#73911b", "#92b706")
    assert set(CHART_COLORS[:4]) == set(STRIPE)


def test_css_has_the_same_tokens():
    """tokens.css and tokens.json have the same names and values."""
    expected = {}
    for group, tokens in json.loads(
        (DESIGN / "tokens.json").read_text("utf-8")
    ).items():
        for name, token in tokens.items() if isinstance(tokens, dict) else ():
            if not name.startswith("$"):
                value = token["$value"]
                text = ", ".join(value) if isinstance(value, list) else value
                expected[f"--maui-{group}-{name}"] = text
    css = (DESIGN / "tokens.css").read_text("utf-8").replace('"', "")

    assert dict(re.findall(r"(--maui-[\w-]+): (.+);", css)) == expected


def test_page_css_uses_only_tokens():
    """page.css writes no color, and every variable that it uses exists."""
    page = (DESIGN / "page.css").read_text("utf-8")

    assert not re.findall(r"#[0-9a-fA-F]{3,8}\b|rgba?\(", page)
    defined = set(re.findall(r"(--maui-[\w-]+):", read_css()))
    assert set(re.findall(r"var\((--maui-[\w-]+)\)", page)) <= defined


@pytest.mark.parametrize(
    ("text", "background"),
    [
        ("text", "background"),
        ("text", "surface"),
        ("text-muted", "background"),
        ("text-muted", "surface"),
        ("navy", "surface"),
        ("blue", "background"),
        ("text-inverse", "navy"),
        ("text-inverse", "blue"),
    ],
)
def test_text_contrast(text, background):
    """Text can be read: 4.5:1, the AA level of WCAG."""
    assert _contrast(COLORS[text], COLORS[background]) >= 4.5


def test_chart_contrast():
    """Plots can be seen on white: 3:1, except lime, a brand color."""
    low = {c for c in CHART_COLORS if _contrast(c, COLORS["background"]) < 3}
    assert low == {COLORS["lime"]}


@pytest.mark.parametrize("vision", [None, *COLOR_BLINDNESS])
def test_neighbors_in_a_chart_are_different(vision):
    """Colors that are next to each other are not alike, also with color blindness."""
    matrix = np.eye(3) if vision is None else np.array(COLOR_BLINDNESS[vision])
    seen = [_oklab(matrix @ _linear(color)) for color in CHART_COLORS]

    distances = [100 * np.linalg.norm(a - b) for a, b in pairwise(seen)]

    assert min(distances) >= (15 if vision is None else 8)
