"""Repository metadata consistency checks.

Guards the documented quality numbers against drift: the test count cited in
README, model-card, portfolio and the top CHANGELOG entry must agree with each
other and with the number of tests pytest actually collects.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _read(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def _documented_counts() -> dict[str, int]:
    readme = _read("README.md")
    model = _read("docs/model-card.md")
    portfolio = _read("docs/portfolio-1page.md")
    changelog = _read("CHANGELOG.md")

    readme_m = re.search(r"（(\d+) tests）", readme)
    model_m = re.search(r"测试 (\d+) passed", model)
    portfolio_m = re.search(r"(\d+) 个 pytest 测试", portfolio)
    # CHANGELOG entries are appended chronologically inside "Unreleased";
    # the most recently added "Tests: N" line there is the current count.
    # Stop before the released 0.1.0 section, whose historical numbers are frozen.
    unreleased = changelog.split("## 0.1.0", 1)[0]
    changelog_matches = re.findall(r"Tests: (\d+) pytest tests", unreleased)

    assert readme_m, "README.md is missing a '（N tests）' count"
    assert model_m, "docs/model-card.md is missing a '测试 N passed' count"
    assert portfolio_m, "docs/portfolio-1page.md is missing an 'N 个 pytest 测试' count"
    assert changelog_matches, "CHANGELOG.md is missing a 'Tests: N pytest tests' entry"
    return {
        "README.md": int(readme_m.group(1)),
        "docs/model-card.md": int(model_m.group(1)),
        "docs/portfolio-1page.md": int(portfolio_m.group(1)),
        "CHANGELOG.md": int(changelog_matches[-1]),
    }


def test_documented_test_count_matches_collected_tests():
    counts = _documented_counts()
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            "-o",
            "addopts=",
            "-p",
            "no:cacheprovider",
            str(ROOT / "tests"),
        ],
        cwd=ROOT,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )
    match = re.search(r"(\d+) tests collected", proc.stdout)
    assert proc.returncode == 0 and match, (proc.stdout + proc.stderr)[-2000:]
    collected = int(match.group(1))
    assert set(counts.values()) == {collected}, (
        f"documented test counts {counts} do not match collected {collected}"
    )
