import mujoco
import numpy as np

import gymnasium as gym
from gymnasium import spaces

class CartPoleEnv(gym.Env):
    obs_dim = 5 # 台車の位置, sin, cos, 台車の速度, 棒の角速度
    act_dim = 1 # 台車に加える力 N

    def __init__(self, seed=0, max_steps=500):
        self.model = mujoco.MjModel.from_xml_path("src/cartpole/cartpole.xml")
        self.data  = mujoco.MjData(self.model)
        self.rng   = np.random.default_rng(seed)
        self.max_steps = max_steps
        self.steps = 0
        self.total = 0.0

    def _obs(self):
        x, angle = self.data.qpos
        v, w     = self.data.qvel
        return np.array([
            x, np.sin(angle), np.cos(angle), v, w
        ], dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.rng.uniform(-0.05, 0.05, self.model.nq)
        self.data.qpos[1] += np.pi # 180度回して真下から始める
        self.data.qvel[:] = self.rng.uniform(-0.05, 0.05, self.model.nv)
        mujoco.mj_forward(self.model, self.data)
        self.steps = 0
        self.total = 0.0
        return self._obs()

    def step(self, action):
        action = np.clip(np.array(action), -1.0, 1.0)
        self.data.ctrl[:] = action
        mujoco.mj_step(self.model, self.data, nstep=2)
        self.steps += 1

        x, angle = self.data.qpos
        upright = (1 + np.cos(angle)) / 2        # 真上1、真下0
        centered = 1 - 0.5 * (x / 1.8) ** 2      # 中央1、端で約0.5
        reward = upright * centered - 0.01 * np.sum(action**2)

        terminated = bool(abs(x) > 1.8)          # 壁(1.8m)に触れる前に終了
        if terminated:
            reward -= 5.0

        self.total += reward
        truncated = self.steps >= self.max_steps
        return self._obs(), reward, terminated, truncated

    # def step(self, action):
    #     action = np.clip(np.array(action), -1.0, 1.0)
    #     self.data.ctrl[:] = action
    #     mujoco.mj_step(self.model, self.data, nstep=2)
    #     self.steps += 1

    #     x, angle = self.data.qpos
    #     upright = (1 + np.cos(angle)) / 2 # 真上1、真下0
    #     centered = 1 - 0.5 * (x / 1.8) ** 2 # 中央1、端で約0.5
    #     reward = upright * centered - 0.01 * np.sum(action**2)
    #     self.total += reward

    #     # terminated = bool(abs(x) > 1.8) # 1.8m以上は終了
    #     terminated = False
    #     truncated = self.steps >= self.max_steps
    #     return self._obs(), reward, terminated, truncated
        