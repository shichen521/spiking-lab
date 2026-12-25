import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    return json.loads((ROOT / "benchmarks" / "results" / name).read_text(encoding="utf-8"))


def test_fi_curve_golden_values():
    fi = _load("fi_curve.json")
    lif = {r["I"]: r["rate_hz"] for r in fi["lif"]}
    izh = {r["I"]: r["rate_hz"] for r in fi["izhikevich"]}
    hh = {r["I"]: r["rate_hz"] for r in fi["hh"]}
    assert lif[1.2] == 20.0 and lif[2.0] == 46.0
    assert izh[4.0] == 8.0 and izh[20.0] == 44.0
    assert hh[8.0] == 58.0 and hh[20.0] == 80.0


def test_toy_task_and_stdp_golden_values():
    task = _load("toy_task.json")
    assert task["final_w"][0] > 0.9
    assert task["final_w"][1] == 0.5
    assert task["cue_a_spikes"] == [10.0]
    assert task["cue_b_spikes"] == []
    stdp = _load("toy_stdp.json")
    assert stdp["final_w"][0] > 0.5
    assert stdp["final_w"][1] < 0.5
