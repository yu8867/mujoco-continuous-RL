from pathlib import Path

import mujoco
import torch
from PIL import Image

from env import DoublePoleEnv
from network import ActorCritic

HERE = Path(__file__).parent

env = DoublePoleEnv()
net = ActorCritic(DoublePoleEnv.obs_dim, DoublePoleEnv.act_dim)
net.load_state_dict(torch.load(f"src/double_pole/models/double_pole.pth"))

renderer = mujoco.Renderer(env.model, height=480, width=640)

# カメラ: 台車を正面から見る
camera = mujoco.MjvCamera()
camera.lookat[:] = [0, 0, 1]  # 見る場所(レールの中央)
camera.distance = 4.0         # 距離
camera.azimuth = 90           # 横方向の向き
camera.elevation = -10        # 少し見下ろす

frames = []
obs, done = env.reset(), False
while not done:
    with torch.no_grad():
        action = net.actor(torch.as_tensor(obs)).numpy()
    obs, reward, terminated, truncated = env.step(action)
    done = terminated or truncated

    if env.steps % 2 == 0:  # 2回に1回だけ撮る
        renderer.update_scene(env.data, camera=camera)
        frames.append(Image.fromarray(renderer.render()))

renderer.close()

path = HERE / "result.gif"
frames[0].save(path, save_all=True, append_images=frames[1:], duration=40, loop=0)
print(f"{path} に保存しました(合計点 {env.total:.1f}、{env.steps}回)")