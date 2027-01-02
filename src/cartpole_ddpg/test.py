"""DDPG (Lillicrap et al., 2015, arXiv:1509.02971) の低次元観測版。

依存: pip install torch numpy "gymnasium[mujoco]"
実行: python ddpg.py --env Pendulum-v1
"""

import argparse
import copy
import math

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ハイパーパラメータ (論文 Section 7)
ACTOR_LR = 1e-4
CRITIC_LR = 1e-3
CRITIC_WEIGHT_DECAY = 1e-2
GAMMA = 0.99
TAU = 0.001
BATCH_SIZE = 64
BUFFER_SIZE = 1_000_000
HIDDEN1 = 400
HIDDEN2 = 300
FINAL_INIT = 3e-3
OU_THETA = 0.15
OU_SIGMA = 0.2


def init_hidden(layer):
    """最終層以外: U[-1/sqrt(f), 1/sqrt(f)] (f は fan-in)"""
    bound = 1.0 / math.sqrt(layer.in_features)
    nn.init.uniform_(layer.weight, -bound, bound)
    nn.init.uniform_(layer.bias, -bound, bound)


def init_final(layer):
    """最終層: 重み・バイアスとも U[-3e-3, 3e-3]"""
    nn.init.uniform_(layer.weight, -FINAL_INIT, FINAL_INIT)
    nn.init.uniform_(layer.bias, -FINAL_INIT, FINAL_INIT)


class Actor(nn.Module):
    """mu(s)。出力は tanh により [-1, 1]。"""

    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.bn0 = nn.BatchNorm1d(state_dim)
        self.fc1 = nn.Linear(state_dim, HIDDEN1)
        self.bn1 = nn.BatchNorm1d(HIDDEN1)
        self.fc2 = nn.Linear(HIDDEN1, HIDDEN2)
        self.bn2 = nn.BatchNorm1d(HIDDEN2)
        self.fc3 = nn.Linear(HIDDEN2, action_dim)
        init_hidden(self.fc1)
        init_hidden(self.fc2)
        init_final(self.fc3)

    def forward(self, state):
        x = self.bn0(state)
        x = F.relu(self.bn1(self.fc1(x)))
        x = F.relu(self.bn2(self.fc2(x)))
        return torch.tanh(self.fc3(x))


class Critic(nn.Module):
    """Q(s, a)。行動は第2隠れ層から入力し、BN は行動入力より前にのみ適用。"""

    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.bn0 = nn.BatchNorm1d(state_dim)
        self.fc1 = nn.Linear(state_dim, HIDDEN1)
        self.bn1 = nn.BatchNorm1d(HIDDEN1)
        self.fc2 = nn.Linear(HIDDEN1 + action_dim, HIDDEN2)
        self.fc3 = nn.Linear(HIDDEN2, 1)
        init_hidden(self.fc1)
        init_hidden(self.fc2)
        init_final(self.fc3)

    def forward(self, state, action):
        x = self.bn0(state)
        x = F.relu(self.bn1(self.fc1(x)))
        x = F.relu(self.fc2(torch.cat([x, action], dim=1)))
        return self.fc3(x)


class OUNoise:
    """Ornstein-Uhlenbeck 過程 (平均 0、時間刻み 1)"""

    def __init__(self, action_dim):
        self.action_dim = action_dim
        self.reset()

    def reset(self):
        self.x = np.zeros(self.action_dim, dtype=np.float32)

    def sample(self):
        self.x = (
            self.x
            - OU_THETA * self.x
            + OU_SIGMA * np.random.standard_normal(self.action_dim)
        ).astype(np.float32)
        return self.x


class ReplayBuffer:
    """(s_t, a_t, r_t, s_{t+1}) を保存し、満杯なら古いものから上書きする。"""

    def __init__(self, state_dim, action_dim):
        self.states = np.zeros((BUFFER_SIZE, state_dim), dtype=np.float32)
        self.actions = np.zeros((BUFFER_SIZE, action_dim), dtype=np.float32)
        self.rewards = np.zeros((BUFFER_SIZE, 1), dtype=np.float32)
        self.next_states = np.zeros((BUFFER_SIZE, state_dim), dtype=np.float32)
        self.pos = 0
        self.size = 0

    def add(self, state, action, reward, next_state):
        self.states[self.pos] = state
        self.actions[self.pos] = action
        self.rewards[self.pos] = reward
        self.next_states[self.pos] = next_state
        self.pos = (self.pos + 1) % BUFFER_SIZE
        self.size = min(self.size + 1, BUFFER_SIZE)

    def sample(self, device):
        idx = np.random.randint(0, self.size, size=BATCH_SIZE)
        return tuple(
            torch.as_tensor(x[idx], device=device)
            for x in (self.states, self.actions, self.rewards, self.next_states)
        )


class DDPG:
    def __init__(self, state_dim, action_dim, device):
        self.device = device
        self.actor = Actor(state_dim, action_dim).to(device)
        self.critic = Critic(state_dim, action_dim).to(device)
        # ターゲットは常に train モード、つまりミニバッチ統計で計算する。
        # そのため BN の移動平均をターゲットへ同期する必要はない。
        self.target_actor = copy.deepcopy(self.actor).requires_grad_(False)
        self.target_critic = copy.deepcopy(self.critic).requires_grad_(False)

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=ACTOR_LR)
        self.critic_opt = torch.optim.Adam(
            self.critic.parameters(), lr=CRITIC_LR, weight_decay=CRITIC_WEIGHT_DECAY
        )
        self.buffer = ReplayBuffer(state_dim, action_dim)

    @torch.no_grad()
    def act(self, state):
        """mu(s)。探索・評価時の BN は移動平均を使う。"""
        s = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        self.actor.eval()
        action = self.actor(s.unsqueeze(0)).squeeze(0).cpu().numpy()
        self.actor.train()
        return action

    def update(self):
        s, a, r, s2 = self.buffer.sample(self.device)

        # y_i = r_i + gamma * Q'(s_{i+1}, mu'(s_{i+1}))
        with torch.no_grad():
            y = r + GAMMA * self.target_critic(s2, self.target_actor(s2))

        # critic: L = 1/N sum_i (y_i - Q(s_i, a_i))^2
        critic_loss = F.mse_loss(self.critic(s, a), y)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        # actor: 方策勾配で J を最大化 (= -Q の最小化)
        actor_loss = -self.critic(s, self.actor(s)).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()

        # theta' <- tau * theta + (1 - tau) * theta'
        self.soft_update(self.critic, self.target_critic)
        self.soft_update(self.actor, self.target_actor)

    @staticmethod
    @torch.no_grad()
    def soft_update(source, target):
        for p, tp in zip(source.parameters(), target.parameters()):
            tp.mul_(1.0 - TAU).add_(TAU * p)


def to_env_action(action, space):
    """[-1, 1] の行動を環境の行動範囲へ変換する。

    ノイズで範囲外に出た行動は環境に渡せないため、ここでのみ範囲内に収める。
    """
    scaled = space.low + (action + 1.0) * 0.5 * (space.high - space.low)
    return np.clip(scaled, space.low, space.high).astype(space.dtype)


def evaluate(agent, env, episodes):
    """探索ノイズなしで評価し、平均収益を返す。"""
    total = 0.0
    for _ in range(episodes):
        state, _ = env.reset()
        done = False
        while not done:
            action = to_env_action(agent.act(state), env.action_space)
            state, reward, terminated, truncated, _ = env.step(action)
            total += float(reward)
            done = terminated or truncated
    return total / episodes


def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    env = gym.make(args.env)
    eval_env = gym.make(args.env)
    eval_env.reset(seed=args.seed + 1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    agent = DDPG(state_dim, action_dim, device)
    noise = OUNoise(action_dim)

    state, _ = env.reset(seed=args.seed)
    for step in range(1, args.steps + 1):
        # a_t = mu(s_t) + N_t
        action = agent.act(state) + noise.sample()
        next_state, reward, terminated, truncated, _ = env.step(
            to_env_action(action, env.action_space)
        )
        agent.buffer.add(state, action, reward, next_state)
        state = next_state

        # ミニバッチ分の遷移が貯まり次第、毎ステップ更新
        if agent.buffer.size >= BATCH_SIZE:
            agent.update()

        if terminated or truncated:
            state, _ = env.reset()
            noise.reset()

        if step % args.eval_interval == 0:
            score = evaluate(agent, eval_env, args.eval_episodes)
            print(f"step {step}: eval return {score:.2f}", flush=True)

    env.close()
    eval_env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", default="Pendulum-v1")
    parser.add_argument("--steps", type=int, default=2_500_000)
    parser.add_argument("--eval-interval", type=int, default=10_000)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    train(parser.parse_args())