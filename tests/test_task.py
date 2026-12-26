import math

from spiking_lab.tasks import run_associative_task, run_neuron


def test_associative_task_learns_cue_a_only():
    res = run_associative_task(trials=60)
    w0, w1 = res["final_w"]
    # Cue 0 paired with teacher: 60 * 0.01 * exp(-5/20) ~= 0.4673
    expected = min(1.0, 0.5 + 60 * 0.01 * math.exp(-5.0 / 20.0))
    assert math.isclose(w0, expected, abs_tol=1e-9)
    assert math.isclose(w1, 0.5, abs_tol=1e-12)
    assert len(res["cue_a_spikes"]) >= 1
    assert res["cue_b_spikes"] == []


def test_untrained_neuron_does_not_fire():
    assert run_neuron([0.5, 0.5], 0) == []
    assert run_neuron([0.5, 0.5], 1) == []


def test_weight_history_is_monotone_during_training():
    res = run_associative_task(trials=10)
    ws = [h["w"][0] for h in res["history"]]
    assert all(b >= a for a, b in zip(ws, ws[1:]))
    assert all(h["w"][1] == 0.5 for h in res["history"])
