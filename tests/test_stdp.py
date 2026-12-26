import math

from spiking_lab.stdp import simulate_stdp, stdp_pair_change


def test_ltp_when_pre_before_post():
    dt = 10.0
    change = stdp_pair_change(dt)
    assert change > 0
    assert math.isclose(change, 0.01 * math.exp(-dt / 20.0), rel_tol=1e-9)


def test_ltd_when_post_before_pre():
    dt = -10.0
    change = stdp_pair_change(dt)
    assert change < 0
    assert math.isclose(change, -0.0105 * math.exp(dt / 20.0), rel_tol=1e-9)


def test_stdp_weights_clipped_and_ordered():
    up = simulate_stdp([10.0], [20.0], w0=0.999)
    assert up["w"] <= 1.0
    assert up["delta"] > 0
    down = simulate_stdp([20.0], [10.0], w0=0.001)
    assert down["w"] >= 0.0
    assert down["delta"] < 0
    # order of input lists must not change the result
    a = simulate_stdp([5.0, 30.0], [15.0, 50.0], w0=0.5)
    b = simulate_stdp([30.0, 5.0], [50.0, 15.0], w0=0.5)
    assert math.isclose(a["w"], b["w"], rel_tol=1e-12)
