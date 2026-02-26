# 📘 Physics-Informed Cyber-Resilient VSC-HVDC System (Week-1 Implementation)

## 📌 Project Overview

This project implements a simplified cyber-physical model of a VSC-HVDC DC link system to study the impact of False Data Injection (FDI) attacks on DC voltage control.

**Week-1 focuses on:**
- Reduced DC link dynamic modeling
- Droop-based voltage control
- False Data Injection attacks
- Residual monitoring
- System vulnerability visualization

This forms the foundation for upcoming physics-informed detection and reinforcement learning-based self-healing.

## 🧠 System Architecture

The project models three layers:

### 1️⃣ Physical Layer

DC link capacitor dynamics:

$$C \frac{dV}{dt} = I_{in} - I_{out}$$

Where:
- $V$ → DC voltage
- $C$ → DC link capacitance
- $I_{in}$ → Converter input current
- $I_{out}$ → Load current

Numerically solved using Euler integration.

### 2️⃣ Control Layer

Droop control regulates DC voltage:

$$I_{in} = K(V_{ref} - V_{measured})$$

Where:
- $V_{ref}$ → Reference voltage
- $K$ → Droop gain
- $V_{measured}$ → Possibly corrupted measurement

### 3️⃣ Cyber Layer

Measurement channel is separated into:
- V_real → True physical voltage
- V_measured → Sensor reading (may be attacked)

This enables realistic cyber-attack simulation.

## ⚠ False Data Injection (FDI) Attacks Implemented

The following attack types are supported:

### ✅ Bias Attack
Adds constant offset:
$$V_{measured} = V_{real} + \text{bias}$$

### ✅ Scaling Attack
Distorts signal proportionally:
$$V_{measured} = V_{real}(1 + \alpha)$$

### ✅ Replay Attack
Feeds outdated voltage values to controller.

### ⏱ Attack Timing
Attacks begin after 1 second to simulate stealth behavior.

## 📊 Residual Monitoring

Residual is computed as:
$$Residual = V_{real} - V_{measured}$$

Currently used only for visualization.

In Week-2, this will form the basis for attack detection logic.

## 📁 Project Structure
```text
Wind power plant/
├── attack.py         # FDI attack models
├── controller.py     # Droop controller
├── hvdc_model.py     # DC link physical dynamics
├── main.py           # Experiment runner
├── simulation.py     # System integration
├── visualization.py  # Plotting results
└── readme.md         # Project documentation
```

# HVDC Cyber Attack Simulation

## 🚀 How to Run

### 1️⃣ Install dependencies
```bash
pip install numpy matplotlib
```

### 1️⃣ Run the simulation
```bash
python main.py
```
## 📈 Expected Outputs

For each scenario:
- Real DC voltage
- Measured voltage
- Residual plot

### Scenarios executed:
- No attack (baseline)
- Bias attack
- Scaling attack
- Replay attack

## 🔎 Observations

### No Attack
- Real ≈ Measured
- Residual ≈ 0
- Stable voltage

### Bias Attack
- Sudden measurement jump
- Controller reacts incorrectly
- Residual spike

### Scaling Attack
- Distorted response
- Possible oscillations

### Replay Attack
- Controller reacts to outdated signal
- Voltage instability possible

## 🎯 What Has Been Achieved (Week-1 Milestones)

- ✔️ Reduced-order HVDC physical model
- ✔️ Closed-loop droop control
- ✔️ Realistic cyber attack injection
- ✔️ Modular research-grade structure
- ✔️ Residual monitoring framework
- ✔️ Visual vulnerability demonstration
