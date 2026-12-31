from pathlib import Path

import mujoco
import numpy as np

XML_PATH = Path(__file__).parent / "arm.xml"

class Arm3DEnv:
    obs_dim = 15 # 3cos, 3sin, 3角速度, 目標の位置(x,y,z), 手先からのズレ(x,y,z)
    act_dim = 3 # 土台:縦(z), 肩:横(y), 手先:横(y)

    def __init__(self, seed=0, max_steps=200):
        self.model = mujoco.MjModel.from_xml_path(str(XML_PATH))
        self.data = mujoco.MjData(self.model)
        self.rng = np.random.default_rng(seed)
        self.max_steps = max_steps
        self.steps = 0
        self.total = 0.0

    def _diff(self):
        # self.data.mocap_pos[0] : 目標の座標
        # self.data.site("tip").xpos : アームの座標
        return self.data.mocap_pos[0] - self.data.site("tip").xpos

    def _obs(self):
        q, w = self.data.qpos, self.data.qvel # position, vector
        return np.concatenate([
            np.sin(q), np.cos(q), w * 0.1, self.data.mocap_pos[0], self._diff()
        ]).astype(np.float32)
    
    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0] = self.rng.uniform(-np.pi, np.pi) # 土台位置を-180~180度で初期化
        self.data.qpos[1] = self.rng.uniform(-0.5, 0.5) # 肩を-28.6~28.6度で初期化
        self.data.qpos[2] = self.rng.uniform(-0.5, 0.5) # 手先を-28.6~28.6度で初期化
        
        # random target
        yaw   = self.rng.uniform(-np.pi, np.pi) # 水平方向 x,y
        pitch = self.rng.uniform(-0.2, 1.2) # 見上げる角度 z -11.5~68.8度
        r     = self.rng.uniform(0.25, 0.5) # 肩からの距離
        # 目標の座標
        x = r * np.cos(pitch) * np.cos(yaw)
        y = r * np.cos(pitch) * np.sin(yaw)
        z = 0.2 + r * np.sin(pitch)
        random_target = np.array([x, y, z])

        # 初期化
        self.data.mocap_pos[0] = random_target
        mujoco.mj_forward(self.model, self.data)

        self.steps = 0
        self.total = 0.0

        return self._obs()

    def step(self, action):
        action = np.array(np.clip(action, -1.0, 1.0))
        self.data.ctrl[:] = action
        mujoco.mj_step(self.model, self.data, nstep=4)
        mujoco.mj_forward(self.model, self.data)
        self.steps += 1

        distance = float(np.linalg.norm(self._diff()))
        reward = 1 - distance - 0.05 * float(np.sum(action**2)) # 動きのペナルティ追加
        if distance < 0.04:
            reward += 1.0
        self.total += reward

        terminated = False # 強制終了なし
        truncated = self.steps >= self.max_steps
        return self._obs(), reward, terminated, truncated




if __name__ == "__main__":
    env = Arm3DEnv()
    env.reset()