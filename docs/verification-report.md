# Verification report (2026-12-26)

Environment: Windows, Python 3.14.10; numpy 2.5.4, scipy 1.18.1, matplotlib 3.11.2; optional cross-check dependency brian2 2.11.0.
Code baseline: `0694860` (AdEx cross-validation); this report is committed in `9dab615`; tag `v0.1.0` points at evidence-binding commit `63a5fac`. Remote: https://github.com/shichen521/spiking-lab (main 16a3256, CI green, Release v0.1.0).

## Commands and results

| Command | Result |
|---|---|
| `powershell -NoProfile -ExecutionPolicy Bypass -File verify.ps1` | `SPIKING_LAB_VERIFY: PASS` (exit 0) |
| `python -m pytest tests -q` | `49 passed` (9 notebooks executed) |
| sdist extraction -> `python -m pytest tests -q` | `49 passed` |
| wheel install -> `import spiking_lab` | version `0.1.0` |
| `python benchmarks/fi_curve.py` | LIF / Izhikevich / HH f-I curves regenerated |
| `python benchmarks/lif_analytic.py` | analytic LIF rate comparison PASS |
| `python benchmarks/dt_convergence.py` | HH RK4 convergence order ~4 |
| `python benchmarks/adex_adaptation.py` | AdEx adaptation sweep written |
| `python benchmarks/compare_brian2_lif.py` | all Brian2 cross-checks PASS |

## Numerical evidence

### Brian2 cross-validation (Euler / RK4 as noted)
- LIF: `max|dv| = 1.35e-13 mV`, spikes 7/7 match.
- Izhikevich: `max|dv| = 4.92e-12`, `max|du| = 1.07e-14`, spikes 10/10 match.
- Hodgkin-Huxley (RK4): `max|dv| = 8.52e-13`, spikes 7/7 match.
- AdEx: `max|dv| = 2.77e-10 mV`, `max|dw| = 1.02e-12 pA`, spikes 5/5 match.
- STDP pair: +10 ms Δw = +0.0060653, −10 ms Δw = −0.0063686; multi-pair w ≈ 0.509621.

### HH RK4 time-step convergence (I = 10, duration 20 ms; reference dt = 0.001 ms)
| dt (ms) | abs error in v (mV) |
|---|---|
| 0.05 | 2.27e-05 |
| 0.025 | 1.78e-06 |
| 0.0125 | 1.22e-07 |
| 0.00625 | 8.00e-09 |

Observed orders: 3.68, 3.86, 3.94 (expected 4). At dt = 0.1 ms the explicit RK4 step diverges (documented as an error-curve boundary).

### AdEx adaptation sweep (500 ms, deterministic)
- 0–500 pA: 0 spikes; 600 pA: 2 spikes (b=0) / 1 (b=80.5); 700 pA: 30 vs 9; 800 pA: 44 vs 17; 900 pA: 56 vs 24.
- Mean adaptation current increases with I (e.g. ~210 pA at 700 pA, b=0).

## Build artifacts
- `dist/spiking_lab-0.1.0-py3-none-any.whl` — 9,816 B, sha256 `44bb88880853045b0609805f5762da284cb2c2a6d9b6680affb1260fa69a8dac`
- `dist/spiking_lab-0.1.0.tar.gz` — 48,760 B, sha256 `aac472ed1f08ad493d453eab9c1bfbfeeb6825aa59b171e9acab8c16a720885d`

The sdist includes notebooks, benchmarks, and tests.
