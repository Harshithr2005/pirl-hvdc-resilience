"""
Holdout Generalization Evaluation

Evaluates PiRL and fair-isolation Black-Box RL on holdout attack settings
that are intentionally different from training-time defaults.

Outputs:
- results/holdout_generalization_report.txt
- results/holdout_generalization.png
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO

from rl_env import HVDCEnv
from rl_env_blackbox import HVDCEnvBlackBox
from attack import FDIAttack


def run_case(model, env, num_steps=40000):
    """Roll out one scenario and collect traces."""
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


def compute_metrics(voltage, power, alarm, attack_start_step, setpoint=400.0, dt=0.0001):
    """Compute consistent holdout metrics for both agents."""
    v = np.array(voltage)
    p = np.array(power)
    a = np.array(alarm)

    voltage_error = np.abs(v - setpoint)
    max_possible_power = float(np.max(p)) if np.max(p) > 0 else 1.0

    attack_start_step = int(max(0, min(attack_start_step, len(v))))
    pre_attack_alarms = a[:attack_start_step]
    attack_alarms = a[attack_start_step:]
    attack_errors = voltage_error[attack_start_step:]
    attack_power = p[attack_start_step:]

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
        "attack_phase_error": attack_phase_error,
        "attack_phase_throughput": attack_phase_throughput,
        "false_positive_rate": false_positive_rate,
        "detection_rate": detection_rate,
        "recovery_time_sec": recovery_time,
    }


def evaluate_model(model, env_class, holdout_cases, num_steps=40000):
    """Evaluate one model across all holdout attack scenarios."""
    metrics = {}

    for case_name, attack in holdout_cases:
        env = env_class()
        env.attack = FDIAttack(attack.attack_type, attack.magnitude, attack.start_step * attack.dt, env.dt)

        voltage, power, alarm = run_case(model, env, num_steps=num_steps)
        metrics[case_name] = compute_metrics(
            voltage,
            power,
            alarm,
            attack_start_step=env.attack.start_step,
            dt=env.dt,
        )

    return metrics


def save_report(pirl_metrics, blackbox_metrics):
    os.makedirs("results", exist_ok=True)
    out_path = "results/holdout_generalization_report.txt"

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("=" * 96 + "\n")
        f.write("HOLDOUT GENERALIZATION REPORT (UNSEEN ATTACK SETTINGS)\n")
        f.write("=" * 96 + "\n\n")

        f.write(
            f"{'Case':<26} {'PiRL Thrpt(%)':<14} {'BB Thrpt(%)':<12} "
            f"{'PiRL Err(V)':<12} {'BB Err(V)':<10} {'Thrpt Gain':<11} {'Err Gain':<10}\n"
        )
        f.write("-" * 96 + "\n")

        case_names = list(pirl_metrics.keys())
        for name in case_names:
            p = pirl_metrics[name]
            b = blackbox_metrics[name]

            thrpt_gain = p["attack_phase_throughput"] - b["attack_phase_throughput"]
            err_gain = b["attack_phase_error"] - p["attack_phase_error"]

            f.write(
                f"{name:<26} "
                f"{p['attack_phase_throughput']:<14.3f} "
                f"{b['attack_phase_throughput']:<12.3f} "
                f"{p['attack_phase_error']:<12.5f} "
                f"{b['attack_phase_error']:<10.5f} "
                f"{thrpt_gain:<11.3f} "
                f"{err_gain:<10.5f}\n"
            )

        avg_thrpt_gain = np.mean([
            pirl_metrics[n]["attack_phase_throughput"] - blackbox_metrics[n]["attack_phase_throughput"]
            for n in case_names
        ])
        avg_err_gain = np.mean([
            blackbox_metrics[n]["attack_phase_error"] - pirl_metrics[n]["attack_phase_error"]
            for n in case_names
        ])

        f.write("\n")
        f.write(f"Average throughput gain (PiRL - BlackBox): {avg_thrpt_gain:.3f}%\n")
        f.write(f"Average error gain (BlackBox - PiRL): {avg_err_gain:.5f} V\n")

    print(f"Saved report: {out_path}")


def save_plot(pirl_metrics, blackbox_metrics):
    os.makedirs("results", exist_ok=True)

    case_names = list(pirl_metrics.keys())
    p_thrpt = [pirl_metrics[n]["attack_phase_throughput"] for n in case_names]
    b_thrpt = [blackbox_metrics[n]["attack_phase_throughput"] for n in case_names]
    p_err = [pirl_metrics[n]["attack_phase_error"] for n in case_names]
    b_err = [blackbox_metrics[n]["attack_phase_error"] for n in case_names]

    x = np.arange(len(case_names))
    width = 0.36

    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    fig.suptitle("Holdout Generalization: PiRL vs Fair-Isolation Black-Box", fontsize=14, fontweight="bold")

    axes[0].bar(x - width / 2, p_thrpt, width=width, label="PiRL", alpha=0.85)
    axes[0].bar(x + width / 2, b_thrpt, width=width, label="Black-Box", alpha=0.85)
    axes[0].set_ylabel("Attack-Phase Throughput (%)")
    axes[0].set_title("Unseen Attack Settings - Throughput")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(case_names, rotation=25, ha="right")
    axes[0].grid(True, axis="y", alpha=0.25)
    axes[0].legend()

    axes[1].bar(x - width / 2, p_err, width=width, label="PiRL", alpha=0.85)
    axes[1].bar(x + width / 2, b_err, width=width, label="Black-Box", alpha=0.85)
    axes[1].set_ylabel("Attack-Phase Error (V)")
    axes[1].set_title("Unseen Attack Settings - Voltage Error")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(case_names, rotation=25, ha="right")
    axes[1].grid(True, axis="y", alpha=0.25)
    axes[1].legend()

    plt.tight_layout()
    out_path = "results/holdout_generalization.png"
    plt.savefig(out_path, dpi=250, bbox_inches="tight")
    print(f"Saved plot: {out_path}")


def main():
    print("=" * 96)
    print("HOLDOUT GENERALIZATION EVALUATION")
    print("PiRL vs Fair-Isolation Black-Box on unseen attack settings")
    print("=" * 96)

    if not os.path.exists("ppo_hvdc_physicsrl.zip"):
        print("ERROR: ppo_hvdc_physicsrl.zip not found")
        return

    if not os.path.exists("ppo_hvdc_blackbox.zip"):
        print("ERROR: ppo_hvdc_blackbox.zip not found")
        return

    # Holdout set is intentionally different from default training setup
    # (training default uses bias attack with magnitude 15.0 at t=2.0s).
    holdout_cases = [
        ("bias_7V_t1.5s", FDIAttack("bias", 7.0, 1.5, 0.0001)),
        ("bias_12V_t3.2s", FDIAttack("bias", 12.0, 3.2, 0.0001)),
        ("scaling_3pct_t1.2s", FDIAttack("scaling", 3.0, 1.2, 0.0001)),
        ("replay_10V_t2.8s", FDIAttack("replay", 10.0, 2.8, 0.0001)),
        ("ramp_6V_t1.8s", FDIAttack("ramp", 6.0, 1.8, 0.0001)),
        ("stealthy_10V_t3.0s", FDIAttack("stealthy", 10.0, 3.0, 0.0001)),
    ]

    pirl_model = PPO.load("ppo_hvdc_physicsrl")
    blackbox_model = PPO.load("ppo_hvdc_blackbox")

    pirl_metrics = evaluate_model(pirl_model, HVDCEnv, holdout_cases)
    blackbox_metrics = evaluate_model(blackbox_model, HVDCEnvBlackBox, holdout_cases)

    save_report(pirl_metrics, blackbox_metrics)
    save_plot(pirl_metrics, blackbox_metrics)

    print("\nHoldout generalization evaluation complete.")


if __name__ == "__main__":
    main()
