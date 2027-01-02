from pathlib import Path

import pandas as pd
import numpy as np
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F

from env import CartPoleEnv
from network import Actor, Critic, ReplayBuffer, soft_update, OUNoise, GaussianNoise

HERE = Path(__file__).parent

BATCH_SIZE = 128
TOTAL_STEPS = 500_000 # 1_000_000
GAMMA = 0.99
POLICY_DELAY = 2
device = "cpu"

env = CartPoleEnv(seed=0)
state = env.reset()
state_dim, action_dim = env.obs_dim, env.act_dim

actor = Actor(state_dim, action_dim).to(device) # μ
critic = Critic(state_dim, action_dim).to(device) # Q
# target network
target_actor = copy.deepcopy(actor).requires_grad_(False) # μ' 勾配計算なし Soft Update
target_critic = copy.deepcopy(critic).requires_grad_(False) # Q' 勾配計算なし Soft Update

# optimizer
actor_optimizer = torch.optim.Adam(actor.parameters(), lr = 1e-4)
critic_optimizer = torch.optim.Adam(critic.parameters(), lr=1e-3, weight_decay=1e-2)

# noise
noise = GaussianNoise(action_dim, device)

# replay buffer
replay_buffer = ReplayBuffer(state_dim, action_dim, BUFFER_SIZE=500000)

recent = []
totals = []
save_reward = []
update_count = 0
for i in range(1, TOTAL_STEPS + 1):

    with torch.no_grad():
        actor.eval()
        state_t = torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
        action = actor(state_t).squeeze(0)
        actor.train()

    # μ' = μ(s|θ) + ε
    action = torch.clip(action + noise.sample(), -1.0, 1.0)
        
    next_state, reward, terminated, truncated = env.step(action)
    replay_buffer.add(state, action, reward, next_state, terminated)
    state = next_state

    if replay_buffer.size >= BATCH_SIZE:
        # update
        update_count += 1
        b_states, b_actions, b_rewards, b_next_states, b_terminated = replay_buffer.sample(BATCH_SIZE, device)

        with torch.no_grad():
            # y_target = r + γQ'(s',a')
            eps = torch.clip(torch.randn_like(b_actions) * 0.2, -0.5, 0.5)
            next_action = torch.clip(target_actor(b_next_states) + eps, -1.0, 1.0)
            target_q1, target_q2 = target_critic(b_next_states, next_action)
            y_target = b_rewards + GAMMA * (1 - b_terminated) * torch.min(target_q1, target_q2)

        # critic loss
        critic_q1, critic_q2 = critic(b_states, b_actions) # Q
        critic_loss = F.mse_loss(y_target, critic_q1) + F.mse_loss(y_target, critic_q2)
        critic_optimizer.zero_grad()
        critic_loss.backward()
        critic_optimizer.step()

        if update_count % POLICY_DELAY == 0:
            # actor loss
            actor_q1, _ = critic(b_states, actor(b_states))
            actor_loss = - actor_q1.mean()
            actor_optimizer.zero_grad()
            actor_loss.backward()
            actor_optimizer.step()

            soft_update(critic, target_critic)
            soft_update(actor, target_actor)

    if terminated or truncated:
        totals.append(env.total)
        recent = totals[-20:]
        print(f"{i}回数 平均の合計点 {np.mean(recent):.1f}")
        state = env.reset()
        noise.reset()

    # save reward for csv
    if (i % 10_000 == 0) and (replay_buffer.size >= BATCH_SIZE):
        save_reward.append([i, np.mean(totals[-20:])])

    # save weight
    if i % 100_000 == 0:
        save_path = HERE / "models" / f"td3_{i}.pth"
        print(save_path)
        torch.save(actor.state_dict(), save_path)

last_save_path = HERE / "models" / f"td3_last.pth"
torch.save(actor.state_dict(), last_save_path)

# save reward
df = pd.DataFrame(save_reward, columns=["step", "reward"])
csv_save_path = HERE / "results" / "result.csv"
df.to_csv(csv_save_path)