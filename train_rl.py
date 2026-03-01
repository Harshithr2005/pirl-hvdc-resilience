import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from rl_env import HVDCEnv


def main():

    # Create environment
    env = HVDCEnv()

    # Optional: check environment correctness
    check_env(env, warn=True)

    # Create PPO model
    model = PPO(
        policy="MlpPolicy",
        env=env,
        verbose=1,
        learning_rate=1e-4,
        n_steps=4096,
        batch_size=128,
        gamma=0.995,
        gae_lambda=0.98,
        clip_range=0.2,
        ent_coef=0.01,
    )

    print("Starting training...")

    model.learn(total_timesteps=300_000)

    print("Training finished.")

    model.save("ppo_hvdc_self_healing")

    print("Model saved.")


if __name__ == "__main__":
    main()