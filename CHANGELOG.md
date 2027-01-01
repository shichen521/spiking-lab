# Changelog

## Unreleased — 2026-12-26

- Added `spiking_lab.network.simulate_lif_network` (80 excitatory + 20 inhibitory LIF network, seedable connectivity, current-based exponential synapses) with 4 tests (`tests/test_network.py`).
- Added notebook `07-balanced-network.ipynb` (spike raster, rate distribution, seed reproducibility).
- Fixed: inhibitory connections in `simulate_lif_network` now subtract current (`weight_inh` is a magnitude); previously the positive weight was added.
- Added `spiking_lab.analysis` (spike counts, firing rates, ISI CV, windowed Fano factor, population rate histogram) with 4 tests (`tests/test_analysis.py`).
- Added notebook `08-network-statistics.ipynb` (population rate histogram, Fano factor and ISI CV of the 80+20 LIF network).
- Added `spiking_lab.models.simulate_adex` (adaptive exponential integrate-and-fire, Euler; 3 tests in `tests/test_adex.py`).
- Added notebook `09-adex.ipynb` (adaptation current reduces 700 pA firing from 30 to 9 spikes in 1000 ms).
- Tests: now 49 pytest tests (including 9 notebook executions and 5 optional Brian2 cross-validation tests); the Brian2 cross-validation now covers AdEx as well.
- 2027-01-01: Added network-level Brian2 cross-validation (`benchmarks/compare_brian2_network.py`): the 80E+20I LIF network (300 ms, seed 0) matches Brian2 2.11.0 on 613/613 spike pairs neuron-by-neuron (max spike-time difference 5.68e-14 ms; per-neuron counts identical), using an effective synaptic time constant so Brian2's Euler decay equals `exp(-dt/tau_syn)` exactly. New test `test_lif_network_matches_brian2_euler`.
- 2027-01-01: Fixed bin edges in `spiking_lab.analysis.fano_factor` / `population_rate_histogram` when `duration` is not a multiple of `bin_ms` (the final window is now truncated at `duration` instead of extending past it; new test `test_bin_edges_truncated_final_window`). Added input validation to `simulate_lif_network` (negative `n_exc`/`n_inh`, `p_connect` outside [0, 1], non-positive `tau_m`/`tau_syn`, negative `t_ref`, negative weight magnitudes).
- 2027-01-01: Added network-statistics cross-validation (`benchmarks/compare_brian2_network_stats.py`): on the same 80E+20I LIF network (300 ms, seed 0, 10 ms bins) the population mean rate (20.4333 Hz), 30-bin population rate histogram, per-neuron windowed Fano factor (mean 0.7957) and per-neuron ISI CV (mean 0.0532 over 99 neurons with >=3 spikes) agree between our analysis pipeline and Brian2 2.11.0 spike trains with maximum absolute differences of 0 (rate, rate histogram, Fano) and 6.38e-16 (ISI CV), well within the 1e-9 tolerance. New test `test_lif_network_statistics_match_brian2`. Tests: 52 pytest tests (7 optional Brian2 cross-checks + 9 notebook executions).
- 2027-01-01: `verify.ps1` now auto-detects a Python interpreter that can `import numpy, pytest` (`python` → `py -3` → `python3`), accepts `-Python <executable>` to pin one, and runs pytest with `-o addopts= -q` so the summary line is visible. Fixes the local case where `python` pointed to a numpy-less venv; verified on Windows PowerShell 5.1: 52 passed in 7.57s, `SPIKING_LAB_VERIFY: PASS`, and `-Python python` correctly fails with exit 1.
- 2027-01-01: Added legal boundary tests for `simulate_lif_network` (`p_connect=0`/`1`, zero weight magnitudes, pure excitatory / pure inhibitory networks, `t_ref=0` vs `t_ref=2`) and analysis boundary/invalid-argument tests (empty spike inputs, exactly 3 spikes CV=1/3, simultaneous spikes -> nan, invalid `duration`/`bin_ms`/`population_size` raise `ValueError`). Tests: 55 pytest tests; `verify.ps1` -> `55 passed in 6.31s`, `SPIKING_LAB_VERIFY: PASS`.
- 2027-01-01: Added `tests/test_repo_consistency.py` guarding the documented test count: README, model-card, portfolio and the top CHANGELOG entry must agree with each other and with the number of tests pytest collects. Aligned the CI test step with local `verify.ps1` (`python -m pytest tests -o addopts= -q`) so the pass/fail summary is visible instead of being hidden by the stacked `-qq`. Tests: 56 pytest tests.
- 2027-01-01: Release verification on the current tree: built `spiking_lab-0.1.0-py3-none-any.whl` (10,077 bytes) and `spiking_lab-0.1.0.tar.gz` (69,651 bytes) with `--no-isolation`. The extracted sdist first failed `test_documented_test_count_matches_collected_tests` because `docs/` was absent from the sdist; fixed by adding `recursive-include docs *.md` to `MANIFEST.in`. Rebuilt: extracted sdist runs `56 passed`, and the wheel installed into a fresh `--system-site-packages` venv imports `spiking_lab` 0.1.0 from `site-packages`. CI sdist check now also asserts `docs/model-card.md` and `docs/portfolio-1page.md` are present. Tests: 56 pytest tests.
- 2027-01-01: Added `simulate_lif_network_sparse` (sparse CSR connectivity for larger LIF networks). Each presynaptic row draws its out-degree from `Binomial(n_total, p_connect)` and picks that many distinct targets uniformly (same random-graph distribution as the dense Bernoulli version); weights are `scipy.sparse.csr_matrix` (`weights[pre, post]`) instead of an `n_total x n_total` dense array. The dense and sparse simulators now share `_validate_network_params` and `_simulate_network_dynamics`; dense arithmetic is unchanged. New tests (`tests/test_network_sparse.py`, 5 tests) cover CSR type/signs, exact dense-vs-sparse dynamics equality for the same weight matrix (spike times/neurons/counts identical, `v_final` max diff 0.0), seed reproducibility, invalid arguments and N=1250 sparse run. New benchmark `benchmarks/network_sparse_scaling.py` -> `benchmarks/results/network_sparse_scaling.json`: dense N=1000 stores 8,000,000 B (0.155 s, 1803 spikes in 100 ms); sparse N=10,000 (8000E+2000I, p=0.02) has nnz=1,999,379, weight storage 24,032,552 B, 3.361 s, 14,260 spikes (wall time machine-dependent). Tests: 61 pytest tests. Release verification on the updated tree: rebuilt wheel 10,843 B / sdist 74,480 B; extracted sdist runs `61 passed`, wheel installed into a fresh `--system-site-packages` venv imports `simulate_lif_network_sparse` from site-packages.

## 0.1.0 — 2026-12-25

First public-ready release.

- Models: LIF, Izhikevich, Hodgkin–Huxley (fixed-step RK4), deterministic and seedable.
- Learning: pairwise STDP and vector/synapse-like `simulate_stdp_synapses`.
- Notebooks: 01 LIF, 02 Izhikevich, 03 HH, 04 STDP, 05 SNN associative cue-learning toy task.
- Benchmarks: f-I curves (LIF / Izhikevich / HH), 50-trial STDP associative learning,
  60-trial SNN cue-learning task (cue A fires, cue B silent).
- Numerical stability: HH RK4 dt-convergence benchmark (`benchmarks/dt_convergence.py`,
  observed orders 3.68/3.86/3.94, dt=0.1 ms diverges).
- Analytic validation: LIF f-I inter-spike intervals match the closed-form
  `T(I)` within 1% (I=1.2–2.0 nA); silent at or below rheobase.
- Tests: 34 pytest tests, including execution of all notebook code cells and golden-value assertions for benchmark JSON; `verify.ps1`. Adds an optional cross-simulator check against Brian2 (LIF/Izhikevich/HH/STDP; skipped when Brian2 is not installed).
- Cross-validation: `benchmarks/compare_brian2_lif.py` matches Brian2 2.11.0: LIF Euler (max |Δv|=1.35e-13 mV, 7/7 spike timestamps, dt=0.1 ms), Izhikevich Euler (max |Δv|=4.92e-12, max |Δu|=1.07e-14, 10/10, dt=0.1 ms), HH RK4 (max |Δv|=8.52e-13 mV, 7/7, dt=0.01 ms).
- Docs: first article (spiking models) and a 10-minute HH/Izhikevich talk script.
- CI: GitHub Actions workflow for pytest + verify.ps1.

- Added notebook `06-numerical-stability` (LIF analytic f-I + HH RK4 dt-convergence).
- Fixed `benchmarks/compare_brian2_lif.py` to add `src/` to `sys.path`, so it runs from a fresh checkout without installing the package.
- Regenerated f-I curves after the cross-validation alignment (LIF at I=2.0 nA now fires 23 spikes / 46 Hz; golden test updated).
- Added STDP cross-validation against Brian2 (event-driven `on_pre`/`on_post`; Δw matches at +10/-10 ms).
