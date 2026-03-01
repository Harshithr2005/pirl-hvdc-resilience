import gymnasium as gym
from gymnasium import spaces
import numpy as np

from hvdc_model import DCHVDC
from controller import DroopController
from attack import FDIAttack
from observer import VoltageObserver
from detection import Detector


class HVDCEnv(gym.Env):

    def __init__(self):
        super(HVDCEnv, self).__init__()

        self.dt = 0.001
        self.T = 3
        self.steps = int(self.T / self.dt)

        # Continuous action space [-1, 1]
        self.action_space = spaces.Box(
            low=np.array([-1.0], dtype=np.float32),
            high=np.array([1.0], dtype=np.float32),
            dtype=np.float32
        )

        # Observations normalized roughly to [-1,1]
        self.observation_space = spaces.Box(
            low=-10,
            high=10,
            shape=(4,),
            dtype=np.float32
        )

        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.hvdc = DCHVDC()
        self.controller = DroopController()

        attack_types = [None, "bias", "scaling", "replay"]
        attack_choice = np.random.choice(attack_types)

        self.attack = FDIAttack(
            attack_type=attack_choice,
            magnitude=np.random.uniform(5, 10),
            start_time=np.random.uniform(0.8, 1.5),
            noise_std=0.2
        )

        self.observer = VoltageObserver()
        self.detector = Detector(threshold=5)

        self.current_step = 0

        # SAFE gain bounds
        self.K_base = 0.5
        self.controller.K = 0.5

        self.prev_voltage = self.hvdc.V

        self.last_measured = self.hvdc.V
        self.last_estimated = self.hvdc.V
        self.last_flag = False

        return self._get_obs(), {}

    def _get_obs(self):
        V_real = self.hvdc.V
        V_measured = self.last_measured
        V_est = self.last_estimated
        residual = V_real - V_measured
        flag = float(self.last_flag)

        # Normalize values
        return np.array([
            (V_measured - 400) / 50,
            (V_est - 400) / 50,
            residual / 50,
            flag
        ], dtype=np.float32)

    def step(self, action):

       # Action is alpha in [-1, 1]
       a = float(action[0])
    
       # Map to [0,1]
       alpha = (a + 1) / 2
       alpha = np.clip(alpha, 0.0, 1.0)
    
       t = self.current_step * self.dt
    
       V_real = self.hvdc.V
       V_measured = self.attack.apply(V_real, t)
    
       # Predict voltage using observer
       V_est = self.observer.predict(
           self.controller.compute_current(V_measured),
           5,
           self.dt
       )
    
       # Blend measurement and estimate
       V_blend = alpha * V_measured + (1 - alpha) * V_est
    
       # Use blended voltage for control
       I_in = self.controller.K * (400 - V_blend)
    
       self.hvdc.step(I_in, 5, self.dt)
    
       # Safety clamp
       self.hvdc.V = np.clip(self.hvdc.V, 300, 500)
    
       # Detection
       residual, flag1 = self.detector.residual_check(V_real, V_measured)
       obs_residual, flag2 = self.detector.observer_check(V_est, V_measured)
       flag = flag1 or flag2
    
       self.last_measured = V_measured
       self.last_estimated = V_est
       self.last_flag = flag
    
       # Stable normalized reward
       voltage_error = (self.hvdc.V - 400) / 50
       
       # Encourage alpha reduction during attack
       alpha_penalty = 0
       if flag:
           alpha_penalty = alpha  # penalize trusting sensor during attack
       
       reward = -voltage_error**2 - 0.5 * float(flag) - 0.5 * alpha_penalty
       reward = float(reward)
    
       self.current_step += 1
       done = self.current_step >= self.steps
    
       return self._get_obs(), reward, done, False, {}