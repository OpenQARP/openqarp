"""The extension template (``templates/extension/``) is CI surface (§15, §20).

Its tests run as a copied template would run them, and its ``openqarp`` pin
admits this release series and no release without the extension contract.
"""

import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

import qarp

TEMPLATE = Path(__file__).resolve().parents[2] / "templates" / "extension"
# The first release carrying the extension contract.
CONTRACT_FLOOR = (0, 2, 1)


def _pyproject() -> dict:
    return tomllib.loads((TEMPLATE / "pyproject.toml").read_text())


def _pin() -> tuple[int, int, int]:
    project = _pyproject()["project"]
    (spec,) = [d for d in project["dependencies"] if d.startswith("openqarp")]
    match = re.fullmatch(r"openqarp~=(\d+)\.(\d+)\.(\d+)", spec.replace(" ", ""))
    assert match is not None, f"template pin {spec!r} is not openqarp~=X.Y.Z"
    major, minor, patch = (int(g) for g in match.groups())
    return major, minor, patch


def test_template_tests_pass():
    pythonpath = os.pathsep.join(
        p for p in (str(TEMPLATE / "src"), os.environ.get("PYTHONPATH")) if p
    )
    env = {**os.environ, "PYTHONPATH": pythonpath, "PYTHONDONTWRITEBYTECODE": "1"}
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "no:cacheprovider",
            "-c",
            str(TEMPLATE / "pyproject.toml"),
            str(TEMPLATE / "tests"),
            "-q",
        ],
        cwd=TEMPLATE,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_template_package_is_found():
    find_packages = pytest.importorskip("setuptools").find_packages
    (where,) = _pyproject()["tool"]["setuptools"]["packages"]["find"]["where"]
    assert find_packages(where=TEMPLATE / where) == ["qarp_extension_template"]


def test_pin_follows_the_release_series():
    major, minor, _ = _pin()
    release = tuple(int(x) for x in qarp.__version__.split(".")[:2])
    assert (major, minor) == release, (
        f"template pins openqarp {major}.{minor}.*, the release is {qarp.__version__}: "
        "a minor release moves the pin (RELEASING.md)"
    )


def test_pin_admits_only_releases_with_the_contract():
    assert _pin() >= CONTRACT_FLOOR
