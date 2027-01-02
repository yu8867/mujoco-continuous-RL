import numpy as np
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F

from env import CartPoleEnv
from network import Actor, Critic, ReplayBuffer, soft_update, OUNoise

BATCH_SIZE = 512
TOTAL_STEPS = 1_000_000
GAMMA = 0.99
device = "mps"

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
noise = OUNoise(action_dim)

# replay buffer
replay_buffer = ReplayBuffer(state_dim, action_dim, BUFFER_SIZE=500000)

recent = []
totals = []
for i in range(1, TOTAL_STEPS + 1):

    with torch.no_grad():
        actor.eval()
        state_t = torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
        action = actor(state_t).squeeze(0).cpu().numpy()
        actor.train()

    # μ' = μ(s|θ) + N
    action = np.clip(action + noise.sample(), -1.0, 1.0).astype(np.float32)
        
    next_state, reward, terminated, truncated = env.step(action)
    replay_buffer.add(state, action, reward, next_state, terminated)
    state = next_state

    if replay_buffer.size >= BATCH_SIZE:
        # update
        b_states, b_actions, b_rewards, b_next_states, b_terminated = replay_buffer.sample(BATCH_SIZE, device)

        with torch.no_grad():
            # y_target = r + γQ'(s',a')
            y_target = b_rewards + GAMMA * (1 - b_terminated) * target_critic(b_next_states, target_actor(b_next_states))

        # critic loss
        y = critic(b_states, b_actions) # Q
        critic_loss = F.mse_loss(y_target, y) # L_critic = MSE(y_target, y)
        critic_optimizer.zero_grad()
        critic_loss.backward()
        critic_optimizer.step()

        # actor loss
        actor_loss = -critic(b_states, actor(b_states)).mean()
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

torch.save(actor.state_dict(), f"src/cartpole_ddpg/models/ddpg.pth")