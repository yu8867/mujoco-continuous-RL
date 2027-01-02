from pathlib import Path

import gymnasium as gym
import numpy as np

XML_PATH = Path(__file__).parent / "arm.xml"

class Hopper:
    obs_dim = 11 # 胴体の高さ, 胴体の傾き, 3cos, 3sin, 3角速度, 
    act_dim = 3 # 腰, ひさ, 足首

    def __init__(self, seed=0, render=False):
        self.env = gym.make("Hopper-v5", render_mode="human" if render else None)
        self.env.reset(seed=seed)
        self.steps = 0
        self.total = 0.0

    @property
    def model(self):
        return self.env.unwrapped.model

    @property
    def data(self):
        return self.env.unwrapped.data
    
    def reset(self):
        obs, _ = self.env.reset()
        self.steps = 0
        self.total = 0.0
        return obs.astype(np.float32)

    def step(self, action):
        action = np.array(np.clip(action, -1.0, 1.0))
        obs, reward, terminated, truncated, _ = self.env.step(action)
        self.steps += 1
        self.total += reward
        return obs.astype(np.float32), reward, terminated, truncated


if __name__ == "__main__":
    env = Arm3DEnv()
    env.reset()