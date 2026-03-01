import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from rl_env import HVDCEnv


def run_episode(env, model=None, collect_alpha=False, reset_env=True):

    if reset_env:
        obs, _ = env.reset()
    else:
        obs = env._get_obs()

    done = False
    voltages = []
    alphas = []

    while not done:
        if model is None:
            action = np.array([0.0])
        else:
            action, _ = model.predict(obs, deterministic=True)

        alpha = (float(action[0]) + 1) / 2
        alphas.append(alpha)

        obs, reward, done, _, _ = env.step(action)
        voltages.append(env.hvdc.V)

    if collect_alpha:
        return np.array(voltages), np.array(alphas)

    return np.array(voltages)


def compute_metrics(voltage_trace, attack_start_time=1.0):

    deviation = np.abs(voltage_trace - 400)

    max_dev = np.max(deviation)
    rms_dev = np.sqrt(np.mean(deviation**2))

    dt = 0.001
    attack_idx = int(attack_start_time / dt)

    band = 5
    sustain_steps = 100

    recovery_time = 3.0  # default if never recovers

    for i in range(attack_idx, len(voltage_trace) - sustain_steps):
        window = deviation[i:i+sustain_steps]
        if np.all(window < band):
            recovery_time = i * dt - attack_start_time
            break

    return max_dev, rms_dev, recovery_time


def main():

    N = 30  # number of random scenarios

    print("Loading trained model...")
    model = PPO.load("ppo_hvdc_self_healing")

    baseline_metrics = []
    rl_metrics = []

    for i in range(N):
        print(f"Scenario {i+1}/{N}")

        # ---- Create fresh environment ----
        env = HVDCEnv()

        # Reset once to generate attack
        obs, _ = env.reset()
        attack_start = env.attack.start_time

        # -------- BASELINE RUN --------
        # Clone environment for fair comparison
        env_base = env
        volt_base = run_episode(env_base, model=None, reset_env=False)
        baseline_metrics.append(compute_metrics(volt_base, attack_start))

        # -------- RL RUN (Same Attack) --------
        # Recreate identical environment
        env_rl = HVDCEnv()
        obs, _ = env_rl.reset()

        # Force same attack parameters
        env_rl.attack.attack_type = env.attack.attack_type
        env_rl.attack.magnitude = env.attack.magnitude
        env_rl.attack.start_time = attack_start

        volt_rl = run_episode(env_rl, model=model, reset_env=False)
        rl_metrics.append(compute_metrics(volt_rl, attack_start))

    baseline_metrics = np.array(baseline_metrics)
    rl_metrics = np.array(rl_metrics)

    print("\n===== AVERAGE RESULTS =====")

    print("\nBaseline:")
    print("Max Dev: {:.2f} ± {:.2f}".format(
        baseline_metrics[:, 0].mean(),
        baseline_metrics[:, 0].std()
    ))
    print("RMS Dev: {:.2f} ± {:.2f}".format(
        baseline_metrics[:, 1].mean(),
        baseline_metrics[:, 1].std()
    ))
    print("Recovery Time: {:.3f} ± {:.3f}".format(
        baseline_metrics[:, 2].mean(),
        baseline_metrics[:, 2].std()
    ))

    print("\nRL:")
    print("Max Dev: {:.2f} ± {:.2f}".format(
        rl_metrics[:, 0].mean(),
        rl_metrics[:, 0].std()
    ))
    print("RMS Dev: {:.2f} ± {:.2f}".format(
        rl_metrics[:, 1].mean(),
        rl_metrics[:, 1].std()
    ))
    print("Recovery Time: {:.3f} ± {:.3f}".format(
        rl_metrics[:, 2].mean(),
        rl_metrics[:, 2].std()
    ))

    # ---- Visualization for one scenario ----
    print("\nGenerating visualization for one scenario...")

    env_vis = HVDCEnv()
    obs, _ = env_vis.reset()
    attack_start = env_vis.attack.start_time

    volt_base = run_episode(env_vis, model=None, reset_env=False)

    env_vis_rl = HVDCEnv()
    obs, _ = env_vis_rl.reset()
    env_vis_rl.attack.attack_type = env_vis.attack.attack_type
    env_vis_rl.attack.magnitude = env_vis.attack.magnitude
    env_vis_rl.attack.start_time = attack_start

    volt_rl, alpha_trace = run_episode(
        env_vis_rl, model=model, collect_alpha=True, reset_env=False
    )

    # ---- Voltage comparison plot ----
    plt.figure(figsize=(10, 6))
    plt.plot(volt_base, label="Baseline", linewidth=2)
    plt.plot(volt_rl, label="RL Self-Healing", linewidth=2)
    plt.axhline(400, color="black", linestyle="--", label="Reference")
    plt.xlabel("Time Step")
    plt.ylabel("Voltage (V)")
    plt.title("Voltage Response Under FDI Attack")
    plt.legend()
    plt.grid()
    plt.show()

    # ---- Alpha adaptation plot ----
    plt.figure(figsize=(10, 4))
    plt.plot(alpha_trace)
    plt.title("Adaptive Blending Factor α")
    plt.xlabel("Time Step")
    plt.ylabel("Alpha")
    plt.grid()
    plt.show()


if __name__ == "__main__":
    main()