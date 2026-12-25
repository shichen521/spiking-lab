# Changelog

## 0.1.0 — 2026-12-25

First public-ready release.

- Models: LIF, Izhikevich, Hodgkin–Huxley (fixed-step RK4), deterministic and seedable.
- Learning: pairwise STDP and vector/synapse-like `simulate_stdp_synapses`.
- Notebooks: 01 LIF, 02 Izhikevich, 03 HH, 04 STDP, 05 SNN associative cue-learning toy task.
- Benchmarks: f-I curves (LIF / Izhikevich / HH), 50-trial STDP associative learning,
  60-trial SNN cue-learning task (cue A fires, cue B silent).
- Tests: 26 pytest tests, including execution of all notebook code cells and golden-value assertions for benchmark JSON; `verify.ps1`.
- Docs: first article (spiking models) and a 10-minute HH/Izhikevich talk script.
- CI: GitHub Actions workflow for pytest + verify.ps1.
