# Motorcycle tracking from fixed autonomous-driving sensors

Simulation study for the AAE 590 final project (Purdue University). A motorcycle is tracked from a fixed, co-located radar, lidar and camera. The truth is a lean-driven single-track model that none of the filters contain. The filters use CV, CTRV and CTRA motion models, so the filter model is mismatched with the truth by design.

Filters: EKF, UKF, IMM (CV/CTRV/CTRA) and a bootstrap particle filter (sanity check, all sensors only).
Scenarios: `approach`, `stop_line`, `evasive`, `s_curve`.
Sensor subsets: `lidar`, `lidar2hz`, `radar`, `lidar_cam`

The report is in the course project submission. This repository holds the code that produces every table and figure in it.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```


## Repository layout

```
<package>/         truth model, scenarios, sensors, filter models, ekf.py, ukf.py, imm.py, pf.py, experiments.py (Monte Carlo core)
scripts/           run scripts, table and figure scripts
tests/             unit tests
results/           generated pickles and LaTeX tables (not tracked)
figures/           generated figures (untracked)
```

Adjust the folder names above if they differ in your checkout.

## Reproducing the results

Every script calls the same Monte Carlo core. Each run uses an independent random stream `default_rng([seed, run])`. The main studies use seed 0 and the severity sweep uses seed 1. Truth and measurements are generated once per run and shared by all filters, so comparisons are paired.

Run in this order (all with N = 200 unless noted):

| Step | Script | What it does |
|---|---|---|
| 1 | `run_all.py` | All sensors, all scenarios, all filters (about 29 min at N = 200) |
| 2 | `run_subsets.py` | Sensor subsets, all scenarios, all filters |
| 3 | `q_sweep.py` | Process noise scale sweeps (tuning) |
| 4 | `mismatch_index.py` | Truth-only mismatch index per scenario |
| 5 | `severity_sweep.py` | Maximum-lean sweep (N = 50, seed 1) |
| 6 | `embed_test.py` | IMM with unused states zeroed (N = 100) |

Results are saved as pickles in `results/`.

### Tables

```bash
python scripts/summarize.py       
python scripts/paired.py           

### Figures

```bash
python scripts/make_figures.py       # RMSE bars, ASNEES, early NEES, mode probabilities, regret table
python scripts/fig_scenarios.py      # truth for the four scenarios
python scripts/fig_sensor_geometry.py
python scripts/fig_example_run.py    # one run, estimate error with 3-sigma bounds
python scripts/fig_nees_runs.py <scenario> <subset|main> [N]   # per-run NEES
```

## Method summary

- **State:** `x = [px, py, psi, v, a, omega]` for all filters. The truth state is `[x, y, psi, v, phi, a]` with lean `phi`, first-order lags on the lean and acceleration commands, and limits on lean, braking, acceleration and traction. Truth is integrated with RK4 at 0.01 s.
- **Filter models:** CV (`psi_dot = 0, v_dot = 0`), CTRV (`psi_dot = omega, v_dot = 0`), CTRA (`psi_dot = omega, v_dot = a`).
- **Sensors:** lidar (range, azimuth), radar (range, azimuth, range rate), camera (azimuth). Rates, noise, fields of view and range limits are in the sensor configuration. Measurements are asynchronous and processed sequentially in time order.
- **EKF:** continuous-time covariance propagation with an ODE solver, Joseph-form update.
- **UKF:** sigma points propagated with RK4, process noise added per sub-step.
- **IMM:** three mode-matched EKFs on the shared 6-state vector with a continuous-time Markov chain (rate 1/3 per second).
- **Particle filter:** 3000 particles, systematic resampling, roughening and dither.
- **Process noise:** `Q = alpha * diag(q)` per model, with `alpha` tuned once with all sensors and shared by the EKF, UKF and IMM.
- **Metrics:** steady-state (t > 3 s) RMSE of position, speed and heading, NEES/ASNEES with 95 % chi-square bounds, regret relative to the best single EKF model, and paired per-run differences.

## Tests

```bash
pytest tests/
```

## Notes on the data

The results are simulated only. No real sensor data is used.

## License and contact

`<license>` / Olafur Breki Gudnason, ogudnaso@purdue.edu