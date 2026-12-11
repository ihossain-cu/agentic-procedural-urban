"""The installed generators are the versions this repository was tested with (pinned in requirements.txt)."""

import re
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pytest

# Distribution name -> the major.minor version that requirements.txt pins. urban relies on
# pba.spec internals (_rand_details, LAYOUTS, PALETTES) and pba.typologies, so a new minor version may break it.
COMPATIBLE = {"agentic-procedural-buildings": "0.4", "agentic-procedural-plants": "0.6"}


@pytest.mark.parametrize("dist", sorted(COMPATIBLE))
def test_generator_version(dist):
    try:
        got = version(dist)
    except PackageNotFoundError:
        pytest.fail(f"{dist} is not installed. Run pip install -r requirements.txt, "
                    f"or install it in editable mode next to this repository.")
    want = COMPATIBLE[dist]
    assert got == want or got.startswith(want + "."), (
        f"{dist} {got} is installed, but urban is tested with {want}.x. Install the commit pinned in "
        f"requirements.txt, or run pytest -q against the new version and then update the pin and COMPATIBLE.")


def test_requirements_pin_commits():
    text = (Path(__file__).resolve().parent.parent / "requirements.txt").read_text()
    for dist in COMPATIBLE:
        line = next((l for l in text.splitlines() if l.startswith(dist + " @")), None)
        assert line, f"requirements.txt has no line for {dist}"
        assert re.search(r"@[0-9a-f]{40}$", line), f"requirements.txt must pin {dist} to a full commit hash: {line}"
