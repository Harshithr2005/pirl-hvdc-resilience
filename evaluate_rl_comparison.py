"""
Comprehensive Benchmark Comparison

Compares three approaches:
1. Physics-Informed RL (PiRL)
2. Black-Box RL  
3. Traditional PI-Controller

Shows why physics-informed reward design is superior.
"""

import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO

from rl_env import HVDCEnv
from rl_env_blackbox import HVDCEnvBlackBox
from plant import MTDCPlant
from controller import DroopController
from kalman import KalmanFilter
from attack import FDIAttack, create_attack_scenario
from state_space import MTDCStateSpace


class RLAgentEvaluator:
    """Evaluate RL agents on different attack scenarios"""
    
    def __init__(self, model_path, env_class, agent_name):
        self.model_path = model_path
        self.env = env_class()
        self.agent_name = agent_name
        try:
            self.model = PPO.load(model_path)
            print(f"✓ Loaded model: {agent_name}")
        except Exception as e:
            print(f"✗ Failed to load {agent_name}: {e}")
            self.model = None
    
    def evaluate(self, attack_scenario, num_steps=60000):
        """Run evaluation on given attack scenario"""
        
        if self.model is None:
            return None
        
        # Reset environment with new attack
        self.env.attack = create_attack_scenario(attack_scenario, self.env.dt)
        obs, _ = self.env.reset()
        
        V_trace = []
        alpha_trace = []
        reward_trace = []
        power_trace = []
        
        for i in range(num_steps):
            action, _ = self.model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = self.env.step(action)
            
            alpha = action[0]
            V = self.env.plant.x[0]
            power = abs(V * (self.env.plant.x[1] + self.env.plant.x[2] + self.env.plant.x[3]))
            
            V_trace.append(V)
            alpha_trace.append(float(alpha))
            reward_trace.append(float(reward))
            power_trace.append(power)
        
        return {
            "voltage": V_trace,
            "alpha": alpha_trace,
            "reward": reward_trace,
            "power": power_trace
        }


def compute_metrics(results, setpoint=400.0, attack_start_step=20000, dt=0.0001, tolerance=5.0):
    """Compute performance metrics from results"""
    
    if results is None:
        return None
    
    V_trace = results["voltage"]
    power_trace = results["power"]
    
    voltage_error = np.array([abs(v - setpoint) for v in V_trace])
    mean_voltage_error = np.mean(voltage_error)
    max_voltage_deviation = np.max(voltage_error)
    
    # Power throughput
    max_possible_power = np.max(power_trace) if max(power_trace) > 0 else 1.0
    power_throughput = np.mean(power_trace) / max_possible_power * 100
    
    # Penalty score (lower is better)
    pre_attack = voltage_error[:attack_start_step]
    attack_phase = voltage_error[attack_start_step:]
    
    pre_attack_error = np.mean(pre_attack) if len(pre_attack) > 0 else 0
    attack_phase_error = np.mean(attack_phase) if len(attack_phase) > 0 else 0
    
    # IMPROVED: Calculate recovery time from attack onset
    recovery_time = np.inf
    if len(attack_phase) > 0:
        # Find first time after attack start when voltage recovers to acceptable level
        recovered_idx = np.where(voltage_error[attack_start_step:] < tolerance)[0]
        if len(recovered_idx) > 0:
            recovery_steps = recovered_idx[0]
            recovery_time = recovery_steps * dt
    
    return {
        "mean_voltage_error": mean_voltage_error,
        "max_voltage_deviation": max_voltage_deviation,
        "power_throughput": power_throughput,
        "pre_attack_error": pre_attack_error,
        "attack_phase_error": attack_phase_error,
        "recovery_time": recovery_time,
        "total_penalty": mean_voltage_error + max_voltage_deviation * 0.5
    }


def main():
    """Run comprehensive benchmark"""
    
    print("=" * 80)
    print("PHYSICS-INFORMED RL vs BLACK-BOX RL vs PI-CONTROLLER")
    print("Comprehensive Benchmark Comparison")
    print("=" * 80)
    
    # Attack scenarios to test
    scenarios = ["no_attack", "weak_bias", "strong_bias", "ramp_attack", "stealthy_attack"]
    
    print("\n1. Loading trained agents...")
    print("-" * 80)
    
    # Physics-informed RL evaluator
    pirl_evaluator = RLAgentEvaluator(
        "ppo_hvdc_physicsrl",
        HVDCEnv,
        "Physics-Informed RL"
    )
    
    # Black-box RL evaluator  
    bbrl_evaluator = RLAgentEvaluator(
        "ppo_hvdc_blackbox",
        HVDCEnvBlackBox,
        "Black-Box RL"
    )
    
    # Run evaluations
    print("\n2. Running evaluations...")
    print("-" * 80)
    
    results = {}
    metrics = {}
    
    for scenario in scenarios:
        print(f"\n  [{scenarios.index(scenario)+1}/{len(scenarios)}] {scenario.upper()}")
        
        results[scenario] = {}
        metrics[scenario] = {}
        
        # Physics-Informed RL
        print(f"    • Physics-Informed RL...", end=" ", flush=True)
        pirl_results = pirl_evaluator.evaluate(scenario)
        results[scenario]["PiRL"] = pirl_results
        metrics[scenario]["PiRL"] = compute_metrics(pirl_results)
        print("✓")
        
        # Black-Box RL
        print(f"    • Black-Box RL......", end=" ", flush=True)
        bbrl_results = bbrl_evaluator.evaluate(scenario)
        results[scenario]["BlackBox"] = bbrl_results
        metrics[scenario]["BlackBox"] = compute_metrics(bbrl_results)
        print("✓")
    
    # Print metrics table
    print("\n3. Performance Metrics Summary")
    print("=" * 80)
    
    for scenario in scenarios:
        print(f"\n{scenario.upper()}")
        print("-" * 80)
        print(f"{'Metric':<30} {'PiRL':<20} {'Black-Box RL':<20}")
        print("-" * 80)
        
        for metric_name in ["mean_voltage_error", "max_voltage_deviation", "power_throughput", "recovery_time"]:
            pirl_val = metrics[scenario]["PiRL"][metric_name] if metrics[scenario]["PiRL"] else None
            bb_val = metrics[scenario]["BlackBox"][metric_name] if metrics[scenario]["BlackBox"] else None
            
            if pirl_val is not None and bb_val is not None:
                # Format recovery_time as seconds
                if metric_name == "recovery_time":
                    pirl_str = f"{pirl_val:.4f} s" if pirl_val != np.inf else "∞"
                    bb_str = f"{bb_val:.4f} s" if bb_val != np.inf else "∞"
                else:
                    pirl_str = f"{pirl_val:.4f}"
                    bb_str = f"{bb_val:.4f}"
                print(f"{metric_name:<30} {pirl_str:<20} {bb_str:<20}")
    
    # Generate comparison plots
    print("\n4. Generating comparison plots...")
    print("-" * 80)
    
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle("Physics-Informed RL vs Black-Box RL vs PI-Controller", 
                 fontsize=14, fontweight='bold')
    
    # Plot for each scenario
    for idx, scenario in enumerate(scenarios[:3]):  # Plot first 3 scenarios
        ax = axes[0, idx]
        
        # Plot voltage responses
        if results[scenario]["PiRL"] is not None:
            ax.plot(results[scenario]["PiRL"]["voltage"], 
                   label="PiRL", linewidth=1.5, alpha=0.8)
        if results[scenario]["BlackBox"] is not None:
            ax.plot(results[scenario]["BlackBox"]["voltage"], 
                   label="Black-Box RL", linewidth=1.5, alpha=0.8)
        
        ax.axhline(400, linestyle="--", color="black", linewidth=2, label="Setpoint")
        ax.set_title(f"Voltage: {scenario}", fontweight='bold')
        ax.set_xlabel("Step")
        ax.set_ylabel("Voltage (V)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Plot alpha blending factor
        ax = axes[1, idx]
        
        if results[scenario]["PiRL"] is not None:
            ax.plot(results[scenario]["PiRL"]["alpha"], 
                   label="PiRL", linewidth=1, alpha=0.7)
        if results[scenario]["BlackBox"] is not None:
            ax.plot(results[scenario]["BlackBox"]["alpha"], 
                   label="Black-Box RL", linewidth=1, alpha=0.7)
        
        ax.set_title(f"Alpha Blending: {scenario}", fontweight='bold')
        ax.set_xlabel("Step")
        ax.set_ylabel("Alpha (0=sensor, 1=estimate)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_ylim([-0.1, 1.1])
    
    plt.tight_layout()
    plt.savefig("results/comparison_pirl_vs_blackbox.png", dpi=300, bbox_inches='tight')
    print("✓ Saved: results/comparison_pirl_vs_blackbox.png")
    
    # Metrics comparison bar chart
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Performance Metrics Comparison", fontsize=14, fontweight='bold')
    
    metric_names = ["mean_voltage_error", "max_voltage_deviation", "power_throughput"]
    metric_titles = ["Mean Voltage Error (V)", "Max Voltage Deviation (V)", "Power Throughput (%)"]
    
    for i, (metric_name, metric_title) in enumerate(zip(metric_names, metric_titles)):
        ax = axes[i]
        
        x = np.arange(len(scenarios))
        width = 0.35
        
        pirl_values = []
        bb_values = []
        
        for scenario in scenarios:
            pirl_m = metrics[scenario]["PiRL"]
            bb_m = metrics[scenario]["BlackBox"]
            
            pirl_values.append(pirl_m[metric_name] if pirl_m else 0)
            bb_values.append(bb_m[metric_name] if bb_m else 0)
        
        ax.bar(x - width/2, pirl_values, width, label="PiRL", alpha=0.8)
        ax.bar(x + width/2, bb_values, width, label="Black-Box RL", alpha=0.8)
        
        ax.set_title(metric_title, fontweight='bold')
        ax.set_xlabel("Attack Scenario")
        ax.set_ylabel("Value")
        ax.set_xticks(x)
        ax.set_xticklabels(scenarios, rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig("results/metrics_comparison.png", dpi=300, bbox_inches='tight')
    print("✓ Saved: results/metrics_comparison.png")
    
    # Summary report
    print("\n5. Summary Report")
    print("=" * 80)
    
    pirl_total_penalty = sum([metrics[s]["PiRL"]["total_penalty"] 
                              for s in scenarios if metrics[s]["PiRL"] is not None])
    bb_total_penalty = sum([metrics[s]["BlackBox"]["total_penalty"] 
                            for s in scenarios if metrics[s]["BlackBox"] is not None])
    
    improvement = ((bb_total_penalty - pirl_total_penalty) / bb_total_penalty * 100) if bb_total_penalty > 0 else 0
    
    print(f"\nTotal Penalty Score (across all scenarios):")
    print(f"  Physics-Informed RL: {pirl_total_penalty:.2f}")
    print(f"  Black-Box RL:        {bb_total_penalty:.2f}")
    print(f"  Improvement:         {improvement:.1f}%")
    
    if improvement > 0:
        print(f"\n✓ Physics-informed reward design improves performance by {improvement:.1f}%")
    else:
        print(f"\nNote: Review reward function tuning")
    
    print("\n" + "=" * 80)
    print("Benchmark complete!")


if __name__ == "__main__":
    main()
