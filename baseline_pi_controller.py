import numpy as np
import matplotlib.pyplot as plt

from plant import MTDCPlant
from controller import DroopController
from kalman import KalmanFilter
from attack import FDIAttack, create_attack_scenario
from state_space import MTDCStateSpace


class PIDetectionMitigation:
    """
    Traditional PI-Controller Based Detection and Mitigation Baseline
    
    This baseline represents the traditional "Detection-and-Trip" approach
    enhanced with a simple PI controller for alpha blending when attack detected.
    
    Unlike the RL agent, this uses hand-tuned PI gains.
    """
    
    def __init__(self, chi_threshold=6.63, dt=0.0001):
        self.chi_threshold = chi_threshold
        self.dt = dt
        
        # PI controller gains (hand-tuned)
        self.Kp = 0.5   # Proportional gain
        self.Ki = 0.1   # Integral gain
        
        self.integral_error = 0.0
        self.alpha_prev = 0.0

    def compute_alpha(self, alarm, physics_inconsistency, voltage_error):
        """
        PI-based alpha computation
        
        Simple strategy:
        - No alarm: alpha = 0 (use measurement)
        - Alarm: alpha ramps up based on error magnitude
        """
        if alarm == 0:
            # When no attack detected, use sensor measurement
            target_alpha = 0.0
        else:
            # When attack detected, ramp up alpha based on inconsistency
            target_alpha = min(1.0, self.Kp * physics_inconsistency + 0.2)

        # Smooth transition using PI control
        alpha_error = target_alpha - self.alpha_prev
        self.integral_error += alpha_error * self.dt
        alpha = self.alpha_prev + self.Kp * alpha_error + self.Ki * self.integral_error

        # Saturate
        alpha = np.clip(alpha, 0.0, 1.0)
        self.alpha_prev = alpha

        return alpha


def run_pi_baseline(attack_scenario="strong_bias", num_steps=60000, save_plot=False):
    """
    Run PI-controller baseline experiment
    
    Parameters:
    -----------
    attack_scenario : str
        Name of attack scenario (no_attack, weak_bias, ramp_attack, stealthy_attack, etc.)
    num_steps : int
        Number of simulation steps
    save_plot : bool
        Whether to save plots to results folder
    """
    dt = 0.0001

    # Initialize system components
    plant = MTDCPlant(dt=dt)
    controller = DroopController()
    
    # State-space model for Kalman
    ss = MTDCStateSpace(dt=dt)
    C = np.array([[1, 0, 0, 0]])
    Q = np.eye(4) * 1e-5
    R = np.array([[0.5]])
    kf = KalmanFilter(ss.A_d, ss.b_d, C, Q, R)

    # Attack
    attack = create_attack_scenario(attack_scenario, dt)
    chi_threshold = 6.63

    # PI controller
    pi_controller = PIDetectionMitigation(chi_threshold, dt)

    # Storage
    V_trace = []
    alpha_trace = []
    alarm_trace = []
    power_trace = []

    # Run simulation
    print(f"Running PI-Controller Baseline: {attack_scenario}")
    for step in range(num_steps):
        
        # True measurement
        true_state = plant.x
        V_true = true_state[0]
        
        # Add measurement noise
        y_clean = V_true + np.random.normal(0, 0.05)
        
        # Apply attack
        y_attack = attack.apply(y_clean, step)

        # Kalman filter
        kf.predict()
        residual, S = kf.update(y_attack)

        # Chi-square detection
        J = (residual ** 2) / S
        alarm = 1 if J > chi_threshold else 0

        # Compute physics inconsistency
        V_est = kf.x_hat[0]
        if S > 0:
            physics_inconsistency = float(abs(y_attack - V_est) / np.sqrt(S))
        else:
            physics_inconsistency = 0.0

        # PI-based alpha computation
        voltage_error = abs(plant.x[0] - 400.0)
        alpha = pi_controller.compute_alpha(alarm, physics_inconsistency, voltage_error)

        # Blending
        V_used = alpha * V_est + (1 - alpha) * y_attack

        # Droop control
        Vc1, Vc2, Vc3 = controller.compute(V_used)

        # Plant update
        plant.step(Vc1, Vc2, Vc3)

        # Calculate power (assume currents available)
        power = abs(plant.x[0] * (plant.x[1] + plant.x[2] + plant.x[3]))

        # Store data
        V_trace.append(plant.x[0])
        alpha_trace.append(alpha)
        alarm_trace.append(alarm)
        power_trace.append(power)

    return {
        "voltage": V_trace,
        "alpha": alpha_trace,
        "alarm": alarm_trace,
        "power": power_trace
    }


def compute_metrics(results, setpoint=400.0, attack_start_step=20000):
    """
    Compute performance metrics
    
    Metrics:
    - Mean voltage error
    - Max voltage deviation
    - Power throughput (%)
    - Response time to attack
    """
    V_trace = results["voltage"]
    power_trace = results["power"]
    alarm_trace = results["alarm"]
    
    # Voltage metrics
    voltage_error = np.array([abs(v - setpoint) for v in V_trace])
    mean_voltage_error = np.mean(voltage_error)
    max_voltage_deviation = np.max(voltage_error)
    
    # Power throughput
    max_possible_power = np.max(power_trace) if max(power_trace) > 0 else 1.0
    power_throughput = np.mean(power_trace) / max_possible_power * 100
    
    # Attack detection response time
    attack_phase_alarms = alarm_trace[attack_start_step:]
    if len(attack_phase_alarms) > 0:
        first_detection_step = attack_phase_alarms.index(1) if 1 in attack_phase_alarms else len(attack_phase_alarms)
        response_time = (attack_start_step + first_detection_step) * 0.0001  # Convert to seconds
    else:
        response_time = np.inf
    
    return {
        "mean_voltage_error": mean_voltage_error,
        "max_voltage_deviation": max_voltage_deviation,
        "power_throughput": power_throughput,
        "response_time_sec": response_time
    }


def main():
    """
    Run PI-controller baseline on different attack scenarios
    and compare performance
    """
    
    scenarios = ["no_attack", "weak_bias", "strong_bias", "ramp_attack", "stealthy_attack"]
    
    results = {}
    metrics = {}
    
    print("=" * 70)
    print("PI-CONTROLLER BASELINE BENCHMARK")
    print("=" * 70)
    
    # Run all scenarios
    for scenario in scenarios:
        print(f"\n[{scenarios.index(scenario)+1}/{len(scenarios)}] Testing: {scenario}")
        results[scenario] = run_pi_baseline(scenario, num_steps=60000)
        metrics[scenario] = compute_metrics(results[scenario])
        
        print(f"  Mean Voltage Error: {metrics[scenario]['mean_voltage_error']:.3f} V")
        print(f"  Max Deviation: {metrics[scenario]['max_voltage_deviation']:.3f} V")
        print(f"  Power Throughput: {metrics[scenario]['power_throughput']:.1f}%")
        print(f"  Response Time: {metrics[scenario]['response_time_sec']:.4f} sec")

    # Plot comparison
    print("\n" + "=" * 70)
    print("Generating plots...")
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Voltage response
    ax = axes[0, 0]
    for scenario in scenarios[:3]:  # Plot first 3
        ax.plot(results[scenario]["voltage"], label=scenario, linewidth=1)
    ax.axhline(400, linestyle="--", color="black", linewidth=2, label="Setpoint")
    ax.set_title("PI-Controller: Voltage Response", fontsize=12, fontweight='bold')
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Voltage (V)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Alpha trace
    ax = axes[0, 1]
    for scenario in scenarios[:3]:
        ax.plot(results[scenario]["alpha"], label=scenario, linewidth=0.8, alpha=0.7)
    ax.set_title("PI-Controller: Alpha Blending Factor", fontsize=12, fontweight='bold')
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Alpha")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 1.1])
    
    # Metrics comparison
    ax = axes[1, 0]
    metric_names = ["mean_voltage_error", "max_voltage_deviation"]
    x = np.arange(len(scenarios))
    width = 0.35
    for i, metric_name in enumerate(metric_names):
        values = [metrics[s][metric_name] for s in scenarios]
        ax.bar(x + i*width, values, width, label=metric_name.replace("_", " "))
    ax.set_title("Voltage Performance Metrics", fontsize=12, fontweight='bold')
    ax.set_xlabel("Attack Scenario")
    ax.set_ylabel("Error (V)")
    ax.set_xticks(x + width/2)
    ax.set_xticklabels(scenarios, rotation=45, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    # Power throughput
    ax = axes[1, 1]
    power_values = [metrics[s]["power_throughput"] for s in scenarios]
    colors = ['green' if p > 95 else 'orange' if p > 90 else 'red' for p in power_values]
    ax.bar(scenarios, power_values, color=colors, alpha=0.7)
    ax.axhline(95, linestyle="--", color="green", linewidth=2, label="95% Target")
    ax.set_title("Power Throughput", fontsize=12, fontweight='bold')
    ax.set_xlabel("Attack Scenario")
    ax.set_ylabel("Power Throughput (%)")
    ax.set_xticklabels(scenarios, rotation=45, ha='right')
    ax.set_ylim([0, 110])
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig("results/baseline_pi_comparison.png", dpi=300, bbox_inches='tight')
    print("✓ Saved: results/baseline_pi_comparison.png")
    plt.show()
    
    # Save metrics to file
    print("\nSaving metrics...")
    with open("results/baseline_pi_metrics.txt", "w", encoding="utf-8") as f:
        f.write("PI-CONTROLLER BASELINE METRICS\n")
        f.write("=" * 70 + "\n\n")
        for scenario in scenarios:
            f.write(f"\n{scenario.upper()}\n")
            f.write("-" * 70 + "\n")
            for metric_name, value in metrics[scenario].items():
                f.write(f"  {metric_name}: {value:.6f}\n")
    print("✓ Saved: results/baseline_pi_metrics.txt")


if __name__ == "__main__":
    main()
