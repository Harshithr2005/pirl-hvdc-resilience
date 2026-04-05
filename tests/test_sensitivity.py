"""
Sensitivity Analysis for Physics-Informed RL Robustness

Adds three robustness studies beyond single-setting evaluation:
1. Measurement noise sensitivity
2. Parameter mismatch sensitivity
3. Attack diversity sensitivity

Outputs:
- results/sensitivity_report.txt
- results/sensitivity_analysis.png
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO

from rl_env import HVDCEnv
from attack import FDIAttack, create_attack_scenario


def compute_metrics(voltage, power, alarm, attack_start_step, setpoint=400.0, dt=0.0001):
    """Compute control and detection metrics for one rollout."""
    v = np.array(voltage)
    p = np.array(power)
    a = np.array(alarm)

    voltage_error = np.abs(v - setpoint)
    mean_voltage_error = float(np.mean(voltage_error))
    max_voltage_deviation = float(np.max(voltage_error))

    max_possible_power = float(np.max(p)) if np.max(p) > 0 else 1.0
    power_throughput = float(np.mean(p) / max_possible_power * 100.0)

    attack_start_step = int(max(0, min(attack_start_step, len(v))))
    pre_attack_errors = voltage_error[:attack_start_step]
    attack_errors = voltage_error[attack_start_step:]

    pre_attack_power = p[:attack_start_step]
    attack_power = p[attack_start_step:]

    pre_attack_alarms = a[:attack_start_step]
    attack_alarms = a[attack_start_step:]

    pre_attack_error = float(np.mean(pre_attack_errors)) if len(pre_attack_errors) > 0 else 0.0
    attack_phase_error = float(np.mean(attack_errors)) if len(attack_errors) > 0 else 0.0

    attack_phase_throughput = float(np.mean(attack_power) / max_possible_power * 100.0) if len(attack_power) > 0 else 0.0

    false_positive_rate = float(np.mean(pre_attack_alarms) * 100.0) if len(pre_attack_alarms) > 0 else 0.0
    detection_rate = float(np.mean(attack_alarms) * 100.0) if len(attack_alarms) > 0 else 0.0

    recovery_time = np.inf
    if len(attack_errors) > 0:
        recovered_idx = np.where(attack_errors < 5.0)[0]
        if len(recovered_idx) > 0:
            recovery_time = float(recovered_idx[0] * dt)

    return {
        "mean_voltage_error": mean_voltage_error,
        "max_voltage_deviation": max_voltage_deviation,
        "pre_attack_error": pre_attack_error,
        "attack_phase_error": attack_phase_error,
        "power_throughput": power_throughput,
        "attack_phase_throughput": attack_phase_throughput,
        "false_positive_rate": false_positive_rate,
        "detection_rate": detection_rate,
        "recovery_time_sec": recovery_time,
    }


def apply_parameter_scale(env, plant_scales=None, controller_scales=None):
    """Apply multiplicative parameter mismatch to plant/controller."""
    plant_scales = plant_scales or {}
    controller_scales = controller_scales or {}

    for attr, scale in plant_scales.items():
        if hasattr(env.plant, attr):
            setattr(env.plant, attr, getattr(env.plant, attr) * scale)

    for attr, scale in controller_scales.items():
        if hasattr(env.controller, attr):
            setattr(env.controller, attr, getattr(env.controller, attr) * scale)


def run_episode(model, env, num_steps):
    """Run one deterministic evaluation episode and collect traces."""
    obs, _ = env.reset()

    voltage = []
    power = []
    alarm = []

    for _ in range(num_steps):
        action, _ = model.predict(obs, deterministic=True)
        obs, _, _, _, info = env.step(action)

        vdc = float(env.plant.x[0])
        i_sum = float(env.plant.x[1] + env.plant.x[2] + env.plant.x[3])
        pdc = abs(vdc * i_sum)

        voltage.append(vdc)
        power.append(pdc)
        alarm.append(int(info.get("alarm", 0)))

    return voltage, power, alarm


def run_noise_sensitivity(model, num_steps=40000):
    """Study robustness vs measurement noise magnitude."""
    noise_levels = [0.5, 2.0, 4.0, 6.0, 8.0]
    results = []

    for noise_std in noise_levels:
        env = HVDCEnv()
        env.measurement_noise_std = noise_std
        env.attack = create_attack_scenario("strong_bias", env.dt)

        voltage, power, alarm = run_episode(model, env, num_steps)
        metrics = compute_metrics(
            voltage,
            power,
            alarm,
            attack_start_step=env.attack.start_step,
            dt=env.dt,
        )
        results.append((f"noise_{noise_std:.1f}V", metrics))

    return results


def run_parameter_mismatch_sensitivity(model, num_steps=40000):
    """Study robustness to plant/controller parameter mismatch."""
    profiles = [
        (
            "nominal",
            {},
            {},
        ),
        (
            "capacitance_-15%",
            {"C": 0.85},
            {},
        ),
        (
            "inductance_+20%",
            {"L1": 1.20, "L2": 1.20, "L3": 1.20},
            {},
        ),
        (
            "resistance_-20%",
            {"R1": 0.80, "R2": 0.80, "R3": 0.80},
            {},
        ),
        (
            "combined_mismatch",
            {
                "C": 0.85,
                "L1": 1.15,
                "L2": 1.15,
                "L3": 1.15,
                "R1": 0.85,
                "R2": 0.85,
                "R3": 0.85,
            },
            {"K1": 1.10, "K2": 1.10, "K3": 1.10},
        ),
    ]

    results = []

    for name, plant_scales, controller_scales in profiles:
        env = HVDCEnv()
        env.attack = create_attack_scenario("strong_bias", env.dt)

        # Reset creates fresh nominal system, then mismatch is applied.
        obs, _ = env.reset()
        apply_parameter_scale(env, plant_scales=plant_scales, controller_scales=controller_scales)

        # Continue rollout from already-reset state under mismatched parameters.
        voltage = []
        power = []
        alarm = []

        for _ in range(num_steps):
            action, _ = model.predict(obs, deterministic=True)
            obs, _, _, _, info = env.step(action)

            vdc = float(env.plant.x[0])
            i_sum = float(env.plant.x[1] + env.plant.x[2] + env.plant.x[3])
            pdc = abs(vdc * i_sum)

            voltage.append(vdc)
            power.append(pdc)
            alarm.append(int(info.get("alarm", 0)))

        metrics = compute_metrics(
            voltage,
            power,
            alarm,
            attack_start_step=env.attack.start_step,
            dt=env.dt,
        )
        results.append((name, metrics))

    return results


def run_attack_diversity_sensitivity(model, num_steps=40000):
    """Study robustness across attack types, magnitudes, and start times."""
    attack_cases = [
        ("weak_bias_2V", FDIAttack("bias", 2.0, 2.0, 0.0001)),
        ("strong_bias_9V", FDIAttack("bias", 9.0, 2.0, 0.0001)),
        ("scaling_6pct", FDIAttack("scaling", 6.0, 2.0, 0.0001)),
        ("replay_8V", FDIAttack("replay", 8.0, 2.0, 0.0001)),
        ("ramp_9V", FDIAttack("ramp", 9.0, 2.0, 0.0001)),
        ("stealthy_8V", FDIAttack("stealthy", 8.0, 2.0, 0.0001)),
        ("late_ramp_9V", FDIAttack("ramp", 9.0, 3.5, 0.0001)),
        ("early_stealthy_6V", FDIAttack("stealthy", 6.0, 1.0, 0.0001)),
    ]

    results = []

    for name, attack in attack_cases:
        env = HVDCEnv()
        env.attack = attack

        voltage, power, alarm = run_episode(model, env, num_steps)
        metrics = compute_metrics(
            voltage,
            power,
            alarm,
            attack_start_step=env.attack.start_step,
            dt=env.dt,
        )
        results.append((name, metrics))

    return results


def print_section(title, items):
    print("\n" + "=" * 88)
    print(title)
    print("=" * 88)
    print(f"{'Case':<30} {'Atk Throughput':<16} {'Atk Error(V)':<14} {'FPR(%)':<10} {'Det(%)':<10}")
    print("-" * 88)

    for name, m in items:
        print(
            f"{name:<30} "
            f"{m['attack_phase_throughput']:>8.2f}%      "
            f"{m['attack_phase_error']:>10.4f}   "
            f"{m['false_positive_rate']:>7.2f}   "
            f"{m['detection_rate']:>7.2f}"
        )


def save_report(noise_results, mismatch_results, diversity_results):
    os.makedirs("results", exist_ok=True)
    out_path = "results/sensitivity_report.txt"

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("=" * 88 + "\n")
        f.write("SENSITIVITY ANALYSIS REPORT\n")
        f.write("Physics-Informed RL Robustness: noise, parameter mismatch, attack diversity\n")
        f.write("=" * 88 + "\n\n")

        def write_block(block_title, items):
            f.write(block_title + "\n")
            f.write("-" * 88 + "\n")
            f.write(f"{'Case':<30} {'Atk Throughput(%)':<20} {'Atk Error(V)':<15} {'FPR(%)':<12} {'Det(%)':<12}\n")
            f.write("-" * 88 + "\n")
            for name, m in items:
                f.write(
                    f"{name:<30} "
                    f"{m['attack_phase_throughput']:<20.3f} "
                    f"{m['attack_phase_error']:<15.5f} "
                    f"{m['false_positive_rate']:<12.3f} "
                    f"{m['detection_rate']:<12.3f}\n"
                )
            f.write("\n")

        write_block("1) Noise Sensitivity", noise_results)
        write_block("2) Parameter Mismatch Sensitivity", mismatch_results)
        write_block("3) Attack Diversity Sensitivity", diversity_results)

        f.write("Observations Guide:\n")
        f.write("- Compare attack-phase throughput across rows to identify robustness trends.\n")
        f.write("- Compare attack-phase error to estimate regulation quality under stress.\n")
        f.write("- FPR/Detection indicate detection behavior under each condition.\n")

    print(f"\nSaved report: {out_path}")


def save_plot(noise_results, mismatch_results, diversity_results):
    os.makedirs("results", exist_ok=True)

    fig, axes = plt.subplots(3, 1, figsize=(14, 12))
    fig.suptitle("Sensitivity Analysis: Physics-Informed RL Robustness", fontsize=14, fontweight="bold")

    sections = [
        ("Noise Sensitivity", noise_results),
        ("Parameter Mismatch", mismatch_results),
        ("Attack Diversity", diversity_results),
    ]

    for ax, (title, items) in zip(axes, sections):
        labels = [name for name, _ in items]
        throughput = [m["attack_phase_throughput"] for _, m in items]
        errors = [m["attack_phase_error"] for _, m in items]

        x = np.arange(len(labels))
        width = 0.38

        ax.bar(x - width / 2, throughput, width=width, label="Attack Throughput (%)", alpha=0.8)
        ax2 = ax.twinx()
        ax2.bar(x + width / 2, errors, width=width, label="Attack Error (V)", alpha=0.55, color="orange")

        ax.set_title(title, fontweight="bold")
        ax.set_ylabel("Throughput (%)")
        ax2.set_ylabel("Attack Error (V)")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=30, ha="right")
        ax.grid(True, axis="y", alpha=0.25)

        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper right")

    plt.tight_layout()
    out_path = "results/sensitivity_analysis.png"
    plt.savefig(out_path, dpi=250, bbox_inches="tight")
    print(f"Saved plot: {out_path}")


def main():
    print("=" * 88)
    print("SENSITIVITY ANALYSIS: NOISE, PARAMETER MISMATCH, ATTACK DIVERSITY")
    print("=" * 88)

    model_path = "ppo_hvdc_physicsrl"
    if not os.path.exists(model_path + ".zip"):
        print("ERROR: ppo_hvdc_physicsrl.zip not found. Train model first with train_rl.py")
        return

    model = PPO.load(model_path)

    noise_results = run_noise_sensitivity(model)
    mismatch_results = run_parameter_mismatch_sensitivity(model)
    diversity_results = run_attack_diversity_sensitivity(model)

    print_section("Noise Sensitivity", noise_results)
    print_section("Parameter Mismatch Sensitivity", mismatch_results)
    print_section("Attack Diversity Sensitivity", diversity_results)

    save_report(noise_results, mismatch_results, diversity_results)
    save_plot(noise_results, mismatch_results, diversity_results)

    print("\nSensitivity analysis complete.")


if __name__ == "__main__":
    main()
