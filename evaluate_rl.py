"""
Physics-Informed RL Agent Evaluation

Evaluates the trained physics-informed RL agent on various attack scenarios.
Computes performance metrics aligned with project objectives:
- 95%+ power throughput
- Low false positive rate
- Fast attack detection and mitigation
"""

import numpy as np
import matplotlib.pyplot as plt

from stable_baselines3 import PPO
from rl_env import HVDCEnv
from attack import create_attack_scenario


def evaluate_agent(model_path, attack_scenario="strong_bias", num_steps=60000):
    """
    Evaluate physics-informed RL agent
    
    Parameters:
    -----------
    model_path : str
        Path to saved PPO model
    attack_scenario : str
        Attack type to test
    num_steps : int
        Number of simulation steps
        
    Returns:
    --------
    results : dict
        Voltage, alpha, power traces and metrics
    """
    
    env = HVDCEnv()
    
    # Load trained model
    try:
        model = PPO.load(model_path)
        print(f"✓ Loaded model: {model_path}")
    except Exception as e:
        print(f"✗ Error loading model: {e}")
        return None
    
    # Change attack scenario
    env.attack = create_attack_scenario(attack_scenario, env.dt)
    
    obs, _ = env.reset()
    
    V_trace = []
    alpha_trace = []
    power_trace = []
    alarm_trace = []
    residual_trace = []
    reward_trace = []
    
    for i in range(num_steps):
        
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        
        alpha = float(action[0])
        V = env.plant.x[0]
        power = abs(V * (env.plant.x[1] + env.plant.x[2] + env.plant.x[3]))
        
        V_trace.append(V)
        alpha_trace.append(alpha)
        power_trace.append(power)
        reward_trace.append(reward)
        alarm_trace.append(info.get("alarm", 0))
        residual_trace.append(obs[2])  # residual from observation
    
    return {
        "voltage": V_trace,
        "alpha": alpha_trace,
        "power": power_trace,
        "alarm": alarm_trace,
        "residual": residual_trace,
        "reward": reward_trace
    }


def compute_metrics(results, attack_start_step=20000, setpoint=400.0):
    """
    Compute comprehensive performance metrics
    
    Metrics include:
    - Voltage control performance
    - Power throughput
    - Detection performance
    """
    
    if results is None:
        return None
    
    V = np.array(results["voltage"])
    power = np.array(results["power"])
    alarm = np.array(results["alarm"])
    
    # Voltage metrics
    voltage_error = np.abs(V - setpoint)
    mean_voltage_error = np.mean(voltage_error)
    max_voltage_deviation = np.max(voltage_error)
    
    # Split pre-attack and attack phases
    pre_attack = voltage_error[:attack_start_step]
    attack_phase = voltage_error[attack_start_step:]
    
    # Power metrics
    max_possible_power = np.max(power) if np.max(power) > 0 else 1.0
    avg_power = np.mean(power)
    power_throughput = (avg_power / max_possible_power) * 100
    
    # Attack phase power
    attack_phase_power = np.mean(power[attack_start_step:])
    attack_phase_throughput = (attack_phase_power / max_possible_power) * 100
    
    # Detection metrics
    pre_attack_alarms = np.sum(alarm[:attack_start_step])
    attack_phase_alarms = np.sum(alarm[attack_start_step:])
    
    false_positive_rate = (pre_attack_alarms / attack_start_step) * 100 if attack_start_step > 0 else 0
    detection_rate = (attack_phase_alarms / (len(alarm) - attack_start_step)) * 100 if len(alarm) > attack_start_step else 0
    
    # Recovery time (time to reach within 5V of setpoint after attack)
    post_attack_voltage = np.array(results["voltage"][attack_start_step:])
    within_threshold = np.abs(post_attack_voltage - setpoint) < 5.0
    
    if np.any(within_threshold):
        recovery_steps = np.where(within_threshold)[0]
        recovery_time = recovery_steps[0] * 0.0001  # Convert steps after attack to seconds
    else:
        recovery_time = np.inf
    
    return {
        "mean_voltage_error": mean_voltage_error,
        "max_voltage_deviation": max_voltage_deviation,
        "pre_attack_error": np.mean(pre_attack),
        "attack_phase_error": np.mean(attack_phase),
        "power_throughput": power_throughput,
        "attack_phase_throughput": attack_phase_throughput,
        "false_positive_rate": false_positive_rate,
        "detection_rate": detection_rate,
        "recovery_time_sec": recovery_time
    }


def main():
    """Run comprehensive RL agent evaluation"""
    
    print("=" * 80)
    print("Physics-Informed RL Agent Evaluation")
    print("=" * 80)
    
    # Test scenarios
    scenarios = ["no_attack", "weak_bias", "strong_bias", "ramp_attack", "stealthy_attack"]
    
    results = {}
    metrics = {}
    
    # Evaluate on all scenarios
    print("\nEvaluating on attack scenarios...")
    print("-" * 80)
    
    for scenario in scenarios:
        print(f"\n{scenario.upper()}")
        print("  Running evaluation...", end=" ", flush=True)
        
        results[scenario] = evaluate_agent("ppo_hvdc_physicsrl", scenario)
        metrics[scenario] = compute_metrics(results[scenario])
        
        if metrics[scenario] is not None:
            print("✓")
            print(f"  Mean Voltage Error: {metrics[scenario]['mean_voltage_error']:.4f} V")
            print(f"  Power Throughput: {metrics[scenario]['power_throughput']:.2f}%")
            print(f"  Detection Rate: {metrics[scenario]['detection_rate']:.2f}%")
            print(f"  False Positive Rate: {metrics[scenario]['false_positive_rate']:.2f}%")
            print(f"  Recovery Time: {metrics[scenario]['recovery_time_sec']:.4f} sec")
    
    # Generate plots
    print("\n\nGenerating plots...")
    print("-" * 80)
    
    fig, axes = plt.subplots(3, 2, figsize=(14, 12))
    fig.suptitle("Physics-Informed RL: Multi-Scenario Evaluation", 
                 fontsize=14, fontweight='bold')
    
    # Voltage response
    for idx, scenario in enumerate(scenarios[:2]):
        ax = axes[idx, 0]
        if results[scenario] is not None:
            ax.plot(results[scenario]["voltage"], linewidth=1, label="Voltage")
            ax.axhline(400, linestyle="--", color="black", linewidth=2, label="Setpoint")
            ax.axvline(20000, linestyle=":", color="red", linewidth=1.5, label="Attack Start")
            ax.set_title(f"Voltage Response: {scenario}", fontweight='bold')
            ax.set_ylabel("Voltage (V)")
            ax.set_xlabel("Step")
            ax.legend()
            ax.grid(True, alpha=0.3)
    
    # Alpha trace
    for idx, scenario in enumerate(scenarios[:2]):
        ax = axes[idx, 1]
        if results[scenario] is not None:
            ax.plot(results[scenario]["alpha"], linewidth=0.8, label="Alpha")
            ax.axvline(20000, linestyle=":", color="red", linewidth=1.5, label="Attack Start")
            ax.set_title(f"Alpha Blending: {scenario}", fontweight='bold')
            ax.set_ylabel("Alpha")
            ax.set_xlabel("Step")
            ax.legend()
            ax.grid(True, alpha=0.3)
            ax.set_ylim([0, 1.1])
    
    # Power throughput comparison
    ax = axes[2, 0]
    scenario_names = scenarios
    power_values = [metrics[s]["power_throughput"] for s in scenarios]
    colors = ['green' if p > 95 else 'orange' if p > 90 else 'red' for p in power_values]
    ax.bar(scenario_names, power_values, color=colors, alpha=0.7)
    ax.axhline(95, linestyle="--", color="green", linewidth=2, label="95% Target")
    ax.set_title("Power Throughput Comparison", fontweight='bold')
    ax.set_ylabel("Power Throughput (%)")
    ax.set_xticklabels(scenario_names, rotation=45, ha='right')
    ax.set_ylim([80, 105])
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    # False Positive vs Detection Rate
    ax = axes[2, 1]
    x = np.arange(len(scenarios))
    width = 0.35
    detect_rates = [metrics[s]["detection_rate"] for s in scenarios]
    fp_rates = [metrics[s]["false_positive_rate"] for s in scenarios]
    
    ax.bar(x - width/2, detect_rates, width, label="Detection Rate", alpha=0.8)
    ax.bar(x + width/2, fp_rates, width, label="False Positive Rate", alpha=0.8)
    ax.set_title("Detection Performance", fontweight='bold')
    ax.set_ylabel("Rate (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(scenario_names, rotation=45, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig("results/pirl_evaluation.png", dpi=300, bbox_inches='tight')
    print("✓ Saved: results/pirl_evaluation.png")
    
    # Save metrics to file
    print("✓ Generating report...")
    
    with open("results/pirl_metrics_report.txt", "w",encoding="utf-8") as f:
        f.write("=" * 80 + "\n")
        f.write("Physics-Informed RL Agent - Performance Report\n")
        f.write("=" * 80 + "\n\n")
        
        for scenario in scenarios:
            if metrics[scenario] is not None:
                f.write(f"\n{scenario.upper()}\n")
                f.write("-" * 80 + "\n")
                for metric_name, value in metrics[scenario].items():
                    f.write(f"  {metric_name:<30} : {value:.6f}\n")
        
        f.write("\n" + "=" * 80 + "\n")
        f.write("Summary\n")
        f.write("=" * 80 + "\n")
        
        avg_throughput = np.mean([metrics[s]["attack_phase_throughput"] for s in scenarios if metrics[s] is not None])
        avg_fpr = np.mean([metrics[s]["false_positive_rate"] for s in scenarios if metrics[s] is not None])
        avg_detection = np.mean([metrics[s]["detection_rate"] for s in scenarios if metrics[s] is not None and s != "no_attack"])
        
        f.write(f"\n  Average Power Throughput      : {avg_throughput:.2f}%\n")
        f.write(f"  Average False Positive Rate   : {avg_fpr:.2f}%\n")
        f.write(f"  Average Detection Rate        : {avg_detection:.2f}%\n")
        
        # Per-scenario throughput breakdown
        f.write(f"\n  Per-Scenario Throughput:\n")
        for s in scenarios:
            if metrics[s] is not None:
                f.write(f"    {s:<25} : {metrics[s]['attack_phase_throughput']:.2f}%\n")
    
    print("✓ Saved: results/pirl_metrics_report.txt")
    
    print("\n" + "=" * 80)
    print("Evaluation complete!")


if __name__ == "__main__":
    main()
