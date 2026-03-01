from rl_env import HVDCEnv
import numpy as np

env = HVDCEnv()

obs, _ = env.reset()

print("Initial Observation:", obs)

for _ in range(10):
    action = np.array([0.0])   # no gain change
    obs, reward, done, _, _ = env.step(action)

    print("Obs:", obs)
    print("Reward:", reward)

    if done:
        break