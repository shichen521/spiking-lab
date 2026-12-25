"""Execute all code cells of the Chinese notebooks to keep them reproducible."""

import json
from pathlib import Path

import pytest

NB_DIR = Path(__file__).resolve().parents[1] / "notebooks"
NOTEBOOKS = sorted(NB_DIR.glob("*.ipynb"))


def test_three_notebooks_exist():
    names = [p.name for p in NOTEBOOKS]
    for expected in ("01-lif.ipynb", "02-izhikevich.ipynb", "03-hh.ipynb"):
        assert expected in names


@pytest.mark.parametrize("nb_path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_code_cells_execute(nb_path, monkeypatch):
    import matplotlib

    matplotlib.use("Agg")
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    ns = {"__name__": "__notebook__"}
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        exec(compile(src, str(nb_path), "exec"), ns)
