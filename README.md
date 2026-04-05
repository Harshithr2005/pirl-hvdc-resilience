# Physics-Informed Reinforcement Learning for Autonomous Cyber-Resilience in MTDC Systems

A self-healing framework using Physics-Informed Reinforcement Learning (PiRL) to maintain stability in Multi-Terminal VSC-HVDC systems during False Data Injection Attacks (FDIA).

This repository includes a presentation-ready Streamlit dashboard that summarizes all metrics, comparisons, and robustness results.

## Overview

Traditional MTDC security relies on "Detection-and-Trip" mechanisms that cause power downtime. This project proposes a **self-healing** approach where an RL agent incorporates DC-link state-space physics directly into its reward function, enabling it to validate sensor data against physical laws and autonomously compensate for malicious signal injection — without shutting down the grid.

### Core Idea

The agent controls a **blending factor** (alpha) that decides how much to trust the raw sensor measurement vs. a Kalman filter state estimate:

```
V_used = alpha * V_estimate + (1 - alpha) * V_sensor
```

- **alpha → 1**: Trust the physics-based estimate (use during attacks)
- **alpha → 0**: Trust the sensor reading (use during normal operation)

## System Architecture

```
┌─────────────┐     ┌──────────────┐     ┌─────────────────┐
│  MTDC Plant  │────▶│ Sensor + FDI │────▶│  Kalman Filter  │
│  (3-terminal)│     │   Attack     │     │  (State-Space)  │
└──────┬───────┘     └──────────────┘     └────────┬────────┘
       │                                           │
       │              ┌──────────┐                 │
       └──────────────│  PiRL    │◀────────────────┘
                      │  Agent   │
                      │  (PPO)   │──── alpha ────▶ Droop Controller
                      └──────────┘
```

**Key Components:**

| File | Description |
|------|-------------|
| `plant.py` | 3-terminal MTDC plant model (capacitor + converter dynamics) |
| `state_space.py` | Continuous → discrete state-space model (exact discretization) |
| `kalman.py` | Kalman filter for physics-based state estimation |
| `controller.py` | Droop controller (voltage regulation) |
| `attack.py` | FDI attack models (bias, scaling, replay, ramp, stealthy) |
| `rl_env.py` | Physics-informed RL environment (12-dim observation, physics reward) |
| `rl_env_blackbox.py` | Black-box RL baseline (4-dim observation, voltage-only reward) |

## Physics-Informed Reward Design

The reward function has four components that encode domain knowledge:

1. **Voltage Control** — Penalizes deviation from 400V setpoint
2. **Physics Validation** — Uses Kalman residual + current conservation (I1+I2+I3 ≈ I_load) to detect measurement-physics inconsistency; penalizes low alpha when inconsistency is high
3. **Smoothness** — Penalizes rapid alpha oscillations
4. **Recovery** — Time-weighted bonus for fast voltage recovery after disturbance

**Detection**: Chi-square test on Kalman innovation (threshold 15.1, 99.99% confidence)

## Results

### PiRL Agent Performance (5 Attack Scenarios)

| Scenario | Power Throughput | Mean Voltage Error | Max Deviation | FPR |
|----------|:----------------:|:------------------:|:-------------:|:---:|
| No Attack | 93.51% | 0.087 V | 0.262 V | 5.15% |
| Weak Bias (2V) | 95.28% | 0.174 V | 0.376 V | 4.74% |
| Strong Bias (9V) | 78.36% | 0.563 V | 1.553 V | 5.26% |
| Ramp Attack (9V) | 94.52% | 0.163 V | 0.443 V | 4.92% |
| Stealthy (8V) | 96.76% | 0.144 V | 0.317 V | 5.20% |
| **Average** | **91.69%** | **0.226 V** | **0.590 V** | **5.05%** |

### PiRL vs Black-Box RL Comparison

| Metric | PiRL | Black-Box RL |
|--------|:----:|:------------:|
| Strategy | Trusts Kalman estimate (alpha=1) | Trusts raw sensor (alpha=0) |
| Strong bias throughput | ~80% | ~76% |
| Mean error (strong bias) | 0.56 V | 0.65 V |
| Max deviation (strong bias) | 1.5 V | 1.8 V |

PiRL outperforms under strong attacks where the physics-based estimate provides cleaner control input than the corrupted sensor.

### Scalability (1V–50V Attack Magnitudes)

| Attack Range | PiRL Throughput | Behavior |
|:------------:|:---------------:|----------|
| 1–2V | 93–95% | Near-nominal operation |
| 5–9V | 77–87% | Graceful degradation |
| 12–20V | 60–70% | Reduced but stable |
| 25–50V | 39–56% | Beyond controller authority |

### Combined Scenarios (Noise + Wind + Attacks)

| Condition | Throughput |
|-----------|:----------:|
| 9V attack only | 75.65% |
| 9V + ±3V noise | 74.90% |
| 9V + ±10% wind swing | 81.14% |
| 9V + ±2V noise + ±15% wind | 78.55% |
| 12V + ±4V noise + ±15% wind | 76.04% |
| 15V + ±5V noise + ±20% wind | 66.92% |

## Generated Artifacts

All outputs are saved to `results/`:

| File | Contents |
|------|----------|
| `pirl_metrics_report.txt` | Detailed per-scenario metrics |
| `pirl_evaluation.png` | Voltage response and detection plots |
| `comparison_pirl_vs_blackbox.png` | PiRL vs Black-Box voltage and alpha traces |
| `metrics_comparison.png` | Bar charts comparing error, deviation, throughput |
| `scalability_robustness_curves.png` | Throughput vs attack magnitude curves |
| `scalability_report.txt` | Scalability analysis with findings |
| `combined_scenarios.png` | Multi-factor stress test plots |
| `combined_scenarios_report.txt` | Combined scenario results |
| `comprehensive_validation_report.txt` | Full validation summary |
| `dashboard_overview.png` | Executive KPI bar-chart overview |
| `performance_heatmaps.png` | Scenario-magnitude throughput heatmaps |
| `recovery_analysis.png` | Recovery and error-dynamics visualization |
| `state_trajectories.png` | Plant-state and phase-space behavior |
| `training_progress.png` | Learning and convergence curves |
| `metrics_table.png` | Publication-ready metrics table snapshot |
| `metrics_table.csv` / `metrics_table.json` | Structured exports for dashboard tables |

## Getting Started

### Prerequisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) package manager

### Installation

```bash
git clone <repo-url>
cd "Wind power plant"
uv sync
```

### Training

```bash
# Train Physics-Informed RL agent (1M timesteps, seed-aligned)
uv run train_rl.py

# Train Black-Box RL baseline (1M timesteps, same PPO settings + seed)
uv run train_rl_blackbox.py
```

### Evaluation

```bash
# Core evaluation (generates pirl_metrics_report.txt + plots)
uv run evaluate_rl.py

# PiRL vs Black-Box comparison
uv run evaluate_rl_comparison.py

# Full validation suite (scalability + combined scenarios + reports)
uv run validate_all.py

# Holdout generalization (unseen attack settings)
uv run tests/test_holdout_generalization.py
```

### Individual Tests

```bash
# Scalability across attack magnitudes (1V–50V)
uv run tests/test_scalability.py

# Combined scenarios (noise + wind + attacks)
uv run tests/test_combined_scenarios.py

# Sensitivity studies (noise, parameter mismatch, attack diversity)
uv run tests/test_sensitivity.py

# Holdout generalization (unseen start times/magnitudes/types)
uv run tests/test_holdout_generalization.py

# PI-controller baseline comparison
uv run baseline_pi_controller.py
```

### Dashboard (Recommended for Demo / Submission)

```bash
# Generate dashboard-ready visualizations
uv run visualizations.py

# Launch Streamlit dashboard
uv run launch_dashboard.py
```

Dashboard pages:
- Dashboard Overview
- Performance Analysis
- Scalability & Robustness
- Recovery Dynamics
- State-Space Trajectories
- Training Progress
- Metrics Table
- Comparison Tools

## Project Structure

```
├── plant.py                  # MTDC plant model (3-terminal)
├── state_space.py            # State-space discretization
├── kalman.py                 # Kalman filter
├── controller.py             # Droop controller
├── attack.py                 # FDI attack models
├── rl_env.py                 # Physics-informed RL environment
├── rl_env_blackbox.py        # Black-box RL environment
├── train_rl.py               # PiRL training script
├── train_rl_blackbox.py      # Black-box training script
├── evaluate_rl.py            # PiRL evaluation
├── evaluate_rl_comparison.py # PiRL vs Black-Box comparison
├── baseline_pi_controller.py # PI-controller baseline
├── validate_all.py           # Full validation suite
├── visualizations.py         # Generates dashboard figures and metrics tables
├── ui_dashboard.py           # Streamlit dashboard app
├── launch_dashboard.py       # Dashboard launcher script
├── pyproject.toml            # Dependencies
├── uv.lock                   # Locked dependency versions
├── dashboard_requirements.txt # Optional dashboard dependency list
├── tests/                    # Validation and robustness test modules
│   ├── test_scalability.py
│   ├── test_combined_scenarios.py
│   ├── test_holdout_generalization.py
│   └── test_sensitivity.py
└── results/                  # Generated reports and plots
```

## Dependencies

- `gymnasium` — RL environment interface
- `stable-baselines3` — PPO algorithm
- `torch` — Neural network backend
- `numpy` / `scipy` — Numerical computation
- `matplotlib` — Plotting
- `streamlit` — Interactive dashboard UI
- `plotly` — Interactive charts
- `pandas` — Table processing and filters
