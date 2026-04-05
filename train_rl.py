"""
Train Physics-Informed RL Agent with Convergence Tracking

This trains the RL agent with physics-informed reward function
that validates measurements against DC-link state-space equations.
"""

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
import numpy as np
import matplotlib.pyplot as plt
import random
from rl_env import HVDCEnv

try:
    import torch
except ImportError:
    torch = None


SEED = 42
TOTAL_TIMESTEPS = 1_000_000


class ConvergenceCallback(BaseCallback):
    """
    Custom callback to track training convergence
    """
    def __init__(self, verbose=0):
        super(ConvergenceCallback, self).__init__(verbose)
        self.episode_rewards = []
        self.episode_lengths = []
        self.timesteps_list = []
        self.current_episode_reward = 0.0
        self.current_episode_length = 0
        
    def _on_step(self) -> bool:
        # Extract scalar reward from array
        reward_value = float(self.locals.get("rewards", [0])[0])
        self.current_episode_reward += reward_value
        self.current_episode_length += 1
        
        # Episode ended
        if self.locals.get("dones", [False])[0]:
            self.episode_rewards.append(float(self.current_episode_reward))
            self.episode_lengths.append(self.current_episode_length)
            self.timesteps_list.append(self.num_timesteps)
            
            if len(self.episode_rewards) % 100 == 0:
                avg_reward = np.mean(self.episode_rewards[-100:])
                print(f"Step {self.num_timesteps} | Avg Reward (100 ep): {avg_reward:.2f}")
            
            self.current_episode_reward = 0.0
            self.current_episode_length = 0
        
        return True
    
    def save_convergence_plot(self, save_path="pirl_convergence.png"):
        """Save convergence metrics plot"""
        if len(self.episode_rewards) == 0:
            return
        
        # Convert to numpy array for convolve operations
        episode_rewards_array = np.array(self.episode_rewards)
        episode_lengths_array = np.array(self.episode_lengths)
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        fig.suptitle('Physics-Informed RL Training Convergence', fontsize=14, fontweight='bold')
        
        # Plot 1: Episode Rewards
        axes[0, 0].plot(episode_rewards_array, alpha=0.7, linewidth=0.5, label='Rewards')
        if len(episode_rewards_array) >= 100:
            ma_rewards = np.convolve(episode_rewards_array, np.ones(100)/100, mode='valid')
            axes[0, 0].plot(ma_rewards, 'r-', label='100-episode MA', linewidth=2)
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Reward')
        axes[0, 0].set_title('Episode Rewards')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Plot 2: Cumulative Reward (learning curve)
        cumsum_rewards = np.cumsum(episode_rewards_array)
        axes[0, 1].plot(self.timesteps_list, cumsum_rewards, linewidth=2)
        axes[0, 1].set_xlabel('Timesteps')
        axes[0, 1].set_ylabel('Cumulative Reward')
        axes[0, 1].set_title('Cumulative Episodic Reward')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Plot 3: Episode Lengths
        axes[1, 0].plot(episode_lengths_array, alpha=0.7, linewidth=0.5, label='Lengths')
        if len(episode_lengths_array) >= 100:
            ma_lengths = np.convolve(episode_lengths_array, np.ones(100)/100, mode='valid')
            axes[1, 0].plot(ma_lengths, 'g-', label='100-episode MA', linewidth=2)
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Episode Length')
        axes[1, 0].set_title('Episode Lengths')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Plot 4: Moving Average Reward
        ma_window = min(100, len(episode_rewards_array) // 10)
        if ma_window > 1:
            ma_rewards = np.convolve(episode_rewards_array, np.ones(ma_window)/ma_window, mode='valid')
        else:
            ma_rewards = episode_rewards_array
        
        axes[1, 1].plot(ma_rewards, linewidth=2, color='purple')
        axes[1, 1].axhline(y=np.mean(episode_rewards_array[-100:]), color='r', 
                           linestyle='--', label='Final Avg', linewidth=2)
        axes[1, 1].set_xlabel('Episode')
        axes[1, 1].set_ylabel(f'{ma_window}-Ep Moving Avg Reward')
        axes[1, 1].set_title('Convergence Trend')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ Convergence plot saved: {save_path}")


if __name__ == "__main__":
    
    print("=" * 70)
    print("Training Physics-Informed RL Agent with Convergence Tracking")
    print("=" * 70)
    
    random.seed(SEED)
    np.random.seed(SEED)
    if torch is not None:
        torch.manual_seed(SEED)

    env = HVDCEnv()
    env.reset(seed=SEED)
    callback = ConvergenceCallback()

    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=0.0003,  # Conservative learning rate
        n_steps=2048,
        batch_size=64,         # Standard batch size
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        ent_coef=0.01,         # Low entropy for stable training
        seed=SEED
    )

    print(f"\nTraining for {TOTAL_TIMESTEPS:,} timesteps with convergence tracking...")
    print(f"Seed: {SEED}")
    print("Reward includes physics validation component\n")
    model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=callback)

    print("\nSaving model...")
    model.save("ppo_hvdc_physicsrl")
    
    print("✓ Model saved: ppo_hvdc_physicsrl")
    
    # Save convergence plot
    callback.save_convergence_plot("pirl_convergence.png")
    
    # Print training statistics
    print("\n" + "=" * 70)
    print("Training Statistics")
    print("=" * 70)
    print(f"Total episodes: {len(callback.episode_rewards)}")
    
    if len(callback.episode_rewards) > 0:
        print(f"Final 100-episode avg reward: {np.mean(callback.episode_rewards[-100:]):.2f}")
        print(f"Max episode reward: {np.max(callback.episode_rewards):.2f}")
        print(f"Min episode reward: {np.min(callback.episode_rewards):.2f}")
        print(f"Avg episode length: {np.mean(callback.episode_lengths):.0f} steps")
    else:
        print("⚠ No episodes completed. Check environment termination conditions.")
    print("\nTraining complete!")