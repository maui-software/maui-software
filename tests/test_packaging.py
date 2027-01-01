"""Checks that pyproject.toml matches what the code imports."""

import ast
import importlib.metadata
import re
import sys
import tomllib
from pathlib import Path

import pytest

import maui.utils

ROOT = Path(__file__).parent.parent
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))[
    "project"
]


def _name(requirement):
    """Return the normalized distribution name of a requirement."""
    name = re.match(r"[A-Za-z0-9._-]+", requirement).group()
    return re.sub(r"[-_.]+", "-", name).lower()


def _imported_modules(optional=False):
    """Return the third-party top-level modules that maui imports.

    With `optional`, only the ones imported inside a function.
    """
    modules = set()
    for path in (ROOT / "maui").rglob("*.py"):
        if ".ipynb_checkpoints" in path.parts:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        functions = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
        lazy = {node for function in functions for node in ast.walk(function)}
        for node in ast.walk(tree):
            if optional != (node in lazy):
                continue
            if isinstance(node, ast.Import):
                modules.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                modules.add(node.module.split(".")[0])
    return modules - set(sys.stdlib_module_names) - {"maui"}


@pytest.mark.parametrize("optional", [False, True])
def test_DEP_07_every_import_is_declared(optional):
    """Every third-party import comes from a declared dependency.

    The ones of the `report` extra are only imported inside functions.
    """
    requirements = list(PROJECT["dependencies"])
    if optional:
        requirements += PROJECT["optional-dependencies"]["report"]
    declared = {_name(requirement) for requirement in requirements}
    distributions = importlib.metadata.packages_distributions()
    undeclared = {
        module
        for module in _imported_modules(optional)
        if not declared & {_name(dist) for dist in distributions.get(module, [])}
    }
    assert not undeclared


def test_DEP_03_dependencies_have_no_upper_bound():
    """A cap in a library blocks its users from newer versions."""
    extras = PROJECT["optional-dependencies"].values()
    requirements = PROJECT["dependencies"] + [r for extra in extras for r in extra]
    capped = {_name(r) for r in requirements if re.search(r"<|==|~=|\^", r)}
    assert not capped
    assert PROJECT["requires-python"] == ">=3.11"


def test_LOG_U10_unused_palette_is_removed():
    """The unused palette was the only reason to depend on matplotlib."""
    assert not hasattr(maui.utils, "get_blu_grn_palette")
    assert "matplotlib" not in _imported_modules()
    assert "matplotlib" not in {_name(r) for r in PROJECT["dependencies"]}
