import math

from spiking_lab.stdp import simulate_stdp_synapses


def test_synapses_selectively_potentiate_and_depress():
    # Synapse 0 fires 10 ms before post (LTP); synapse 1 fires 80 ms after post (LTD).
    w0 = [0.5, 0.5]
    res = simulate_stdp_synapses([[10.0], [100.0]], [20.0], w0=w0)
    assert math.isclose(res["w"][0], 0.5 + 0.01 * math.exp(-0.5), rel_tol=1e-9)
    assert math.isclose(res["w"][1], 0.5 - 0.0105 * math.exp(-4.0), rel_tol=1e-9)
    assert res["delta"][0] > 0
    assert res["delta"][1] < 0


def test_synapse_weights_clip_to_bounds():
    res = simulate_stdp_synapses([[0.0], [100.0]], [1.0], w0=[0.999, 0.001],
                                 a_plus=0.5, a_minus=0.5, tau_plus=20.0, tau_minus=20.0)
    assert res["w"][0] == 1.0
    assert res["w"][1] == 0.0
