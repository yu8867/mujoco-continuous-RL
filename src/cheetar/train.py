import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from env import HalfCheetah
from network import ActorCritic

N_ENVS = 16
N_STEPS = 512
BATCH_SIZE = 128
TOTAL_STEPS = 10_000_000
GAMMA = 0.995
GAE_LAMBDA = 0.95
EPOCHS = 4
EPSILON = 0.2

envs = [HalfCheetah(seed=i) for i in range(N_ENVS)]
obs = np.stack([env.reset() for env in envs])
net  = ActorCritic(HalfCheetah.obs_dim, HalfCheetah.act_dim)
optimizer = torch.optim.Adam(net.parameters(), lr=3e-4)

steps_per_iter = N_ENVS * N_STEPS
recent = []

for i in range(1, TOTAL_STEPS // steps_per_iter + 1):
    optimizer.param_groups[0]["lr"] = 3e-4 * (1 - (i - 1) / (TOTAL_STEPS // steps_per_iter))
    data = {
        k: [] for k in ("obs", "action", "logp", "reward", "next_obs", "terminated", "done")
    }
    totals = []

    for _ in range(N_STEPS):
        with torch.no_grad():
            dist = net.dist(torch.as_tensor(obs))
            action = dist.sample()
            logp = dist.log_prob(action).sum(-1)

            # print(obs)
            # print(dist)
            # print(action)
            # print(logp)
            # print("#"*100)

        rewards, next_obs, terminateds, dones, new_obs = [], [], [], [], []
        for env, a in zip(envs, action):
            next_o, reward, terminated, truncated = env.step(a)
            # print(reward)

            rewards.append(reward)
            next_obs.append(next_o)
            terminateds.append(terminated)
            dones.append(terminated or truncated)

            if terminated or truncated:
                totals.append(env.total)
                next_o = env.reset() # 環境を初期化

            new_obs.append(next_o) # 終了していない場合、next_obsで、終了している場合、新しいobsで更新

        data["obs"].append(obs)
        data["action"].append(action.numpy())
        data["logp"].append(logp.numpy())
        data["reward"].append(rewards)
        data["next_obs"].append(np.stack(next_obs))
        data["terminated"].append(terminateds)
        data["done"].append(dones)
        obs = np.stack(new_obs) # obs <- next_obsに更新

    # データをTensorに変換
    data = {k: torch.as_tensor(np.array(v), dtype=torch.float32) for k, v in data.items()}

    # GAE
    with torch.no_grad():
        value = net.value(data["obs"])
        next_value = net.value(data["next_obs"])
        # print(data["obs"].shape, data["next_obs"].shape)
        # print(next_value.shape, value.shape)

    # δ = r + γV(s') - V(s)
    # episode最後の場合V(s') = 0
    delta = data["reward"] + GAMMA * next_value * (1 - data["terminated"]) - value
    gae = torch.zeros(N_ENVS) # (N_ENVS, ) = (8, )
    advantage = torch.zeros_like(delta) # (N_ENVS, N_STEPS) = (8, 256)
    for t in reversed(range(N_STEPS)):
        gae = delta[t] + GAMMA * GAE_LAMBDA * gae * (1 - data["done"][t]) # (N_ENVS, ) = (8, )
        advantage[t] = gae # (N_ENVS, ) = (8, )
    
    advantage, returns = advantage, advantage + value # actor, critic用
    # print(advantage.shape, returns.shape)


    b_obs = data["obs"].flatten(0, 1) # (N_ENVS, N_STEPS, obs_dim) -> (N_ENVS * N_STEPS, obs_dim)
    b_action = data["action"].flatten(0, 1) # (N_ENVS, N_STEPS, act_dim) -> (N_ENVS * N_STEPS, act_dim)
    b_logp = data["logp"].flatten(0, 1) # (N_ENVS, N_STEPS) -> (N_ENVS * N_STEPS, )
    b_advantage = advantage.flatten(0, 1) # (N_ENVS, N_STEPS) -> (N_ENVS * N_STEPS, )
    b_returns = returns.flatten(0, 1) # (N_ENVS, N_STEPS) -> (N_ENVS * N_STEPS, )

    # PPO
    for _ in range(EPOCHS):
        for idx in torch.randperm(len(b_obs)).split(BATCH_SIZE):
            # ratio = π_θ(a|s) / π_θ_old(a|s)
            new_logp = net.dist(b_obs[idx]).log_prob(b_action[idx]).sum(-1)
            ratio = (
                new_logp - b_logp[idx]
            ).exp()

            # print(ratio.shape)

            # actor loss
            # L_{actor} = E[min(rA, clip(r, 1-ε, 1+ε)A)]
            adv = b_advantage[idx]
            # advantageの正規化
            adv = (
                (adv - adv.mean()) / (adv.std() + 1e-8)
            )
            actor_loss = -1 * torch.min(ratio * adv, torch.clip(ratio, 1-EPSILON, 1+EPSILON) * adv).mean()

            # critic loss
            # L_{critic} = MSE(V(s'), V(s))
            critic_loss = F.mse_loss(b_returns[idx], net.value(b_obs[idx]))

            loss = actor_loss + critic_loss * 0.5
            optimizer.zero_grad()

            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()

    recent = (recent + totals)[-20:]
    if recent:
        print(f"{i * steps_per_iter}回  平均の合計点 {np.mean(recent):.1f}")

    if np.mean(recent) >= 2500:
        break

torch.save(net.state_dict(), f"src/cheetar/models/cheetar.pth")