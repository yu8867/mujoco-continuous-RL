import mujoco
import numpy as np

import gymnasium as gym
from gymnasium import spaces

class DoublePoleEnv(gym.Env):
    obs_dim = 8  # 台車の位置, sin1, cos1, sin2, cos2, 台車の速度, 棒１の角速度, 棒２の角速度
    act_dim = 1 # 台車に加える力 N

    def __init__(self, seed=0, from_top=False, max_steps=500):
        self.model = mujoco.MjModel.from_xml_path("src/double_pole/cartpole.xml")
        self.data  = mujoco.MjData(self.model)
        self.rng   = np.random.default_rng(seed)
        self.max_steps = max_steps
        self.steps = 0
        self.total = 0.0
        self.from_top = from_top

    def _obs(self):
        x, angle1, angle2 = self.data.qpos
        v, w1, w2 = self.data.qvel
        return np.array([
            x, np.sin(angle1), np.cos(angle1), np.sin(angle2), np.cos(angle2), v, w1, w2
        ], dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.rng.uniform(-0.05, 0.05, self.model.nq)
        if not self.from_top:
            self.data.qpos[1] += np.pi # 180度回して真下から始める
        else:
            self.data.qpos[1] = 0.0
        self.data.qvel[:] = self.rng.uniform(-0.05, 0.05, self.model.nv)
        mujoco.mj_forward(self.model, self.data)
        self.steps = 0
        self.total = 0.0
        return self._obs()

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64).reshape(-1), -1.0, 1.0)
        self.data.ctrl[:] = action
        mujoco.mj_step(self.model, self.data, nstep=4)
        self.steps += 1

        x, angle1, angle2 = self.data.qpos
        v, w1, w2 = self.data.qvel
        u = float(action[0])

        # 直列2段型（angle2 は angle1 からの相対角）
        abs_angle2 = angle1 + angle2
        h1 = 0.5 * (1.0 + np.cos(angle1))      # 0(真下) 〜 1(真上)
        h2 = 0.5 * (1.0 + np.cos(abs_angle2))  # 0(真下) 〜 1(真上)

        # 先端高さ（両方が真上のとき 1.0）
        tip_height = 0.5 * (h1 + h2)
        upright_bonus = np.exp(-2.0 * (np.sin(angle1) ** 2 + np.sin(abs_angle2) ** 2)) * (tip_height > 0.8)

        center_penalty = 0.05 * (x ** 2)
        ctrl_penalty = 0.001 * (u ** 2)
        vel_penalty = 0.001 * (w1 ** 2 + w2 ** 2)

        reward = float(tip_height + upright_bonus - center_penalty - ctrl_penalty - vel_penalty)

        terminated = bool(abs(x) > 1.8)
        if terminated:
            reward -= 5.0

        self.total += reward
        truncated  = self.steps >= self.max_steps
        return self._obs(), reward, terminated, truncated
