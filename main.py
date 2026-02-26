from simulation import run_simulation
from visualize import plot_results

# -----------------------
# No Attack
# -----------------------
time, V_real, V_measured, residual = run_simulation()
plot_results(time, V_real, V_measured, residual, "No Attack")

# -----------------------
# Bias Attack
# -----------------------
time, V_real, V_measured, residual = run_simulation(
    attack_type="bias",
    magnitude=10
)
plot_results(time, V_real, V_measured, residual, "Bias Attack")

# -----------------------
# Scaling Attack
# -----------------------
time, V_real, V_measured, residual = run_simulation(
    attack_type="scaling",
    magnitude=0.05
)
plot_results(time, V_real, V_measured, residual, "Scaling Attack")

# -----------------------
# Replay Attack
# -----------------------
time, V_real, V_measured, residual = run_simulation(
    attack_type="replay"
)
plot_results(time, V_real, V_measured, residual, "Replay Attack")