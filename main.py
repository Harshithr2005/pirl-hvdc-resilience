from simulation import run_simulation
from visualize import plot_results

# Test cases
scenarios = [
    ("No Attack", None, 0),
    ("Bias Attack", "bias", 10),
    ("Scaling Attack", "scaling", 0.05),
    ("Replay Attack", "replay", 0)
]

for name, attack_type, mag in scenarios:
    results = run_simulation(attack_type=attack_type, magnitude=mag)
    plot_results(results, name)