from pathlib import Path

import mujoco
import torch
from PIL import Image

from env import Hopper
from network import Actor

HERE = Path(__file__).parent

env = Hopper()
actor = Actor(Hopper.obs_dim, Hopper.act_dim)
actor.load_state_dict(torch.load("src/hopper_td3/models/td3_400000.pth"))

renderer = mujoco.Renderer(env.model, height=480, width=640)

# カメラ: Hopper の胴体(torso)を横から追従する
camera = mujoco.MjvCamera()
camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
camera.trackbodyid = mujoco.mj_name2id(
    env.model, mujoco.mjtObj.mjOBJ_BODY, "torso"
)
camera.distance = 3.5   # 距離
camera.azimuth = 90     # 真横から見る角度
camera.elevation = -10  # 少し見下ろす

frames = []
obs, done = env.reset(), False
while not done:
    with torch.no_grad():
        actor.eval()
        state_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        action = actor(state_t).squeeze(0).cpu().numpy()
        actor.train()

    obs, reward, terminated, truncated = env.step(action)
    done = terminated or truncated

    if env.steps % 2 == 0:  # 2回に1回だけ撮る
        renderer.update_scene(env.data, camera=camera)
        frames.append(Image.fromarray(renderer.render()))

renderer.close()

path = HERE / "result_td3_400000.gif"
frames[0].save(path, save_all=True, append_images=frames[1:], duration=40, loop=0)
print(f"{path} に保存しました(合計点 {env.total:.1f}、{env.steps}回)")