import numpy as np
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F


class Actor(nn.Module):
    """a = μ(st|θµ)"""
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.bn0 = nn.BatchNorm1d(state_dim)
        self.fc1 = nn.Linear(state_dim, 512)
        self.bn1 = nn.BatchNorm1d(512)
        self.fc2 = nn.Linear(512, 256)
        self.bn2 = nn.BatchNorm1d(256)
        self.fc3 = nn.Linear(256, action_dim)
        nn.init.uniform_(self.fc3.weight, -3e-3, 3e-3)
        nn.init.uniform_(self.fc3.bias, -3e-3, 3e-3)

    def forward(self, x):
        x = self.bn0(x)
        x = F.relu(self.bn1(self.fc1(x)))
        x = F.relu(self.bn2(self.fc2(x)))
        x = torch.tanh(self.fc3(x)) # 決定論的[-1, 1]
        return x


class Critic(nn.Module):
    """Q1(s,a|θQ), Q2(s,a|θQ)"""
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.fc1_q1 = nn.Linear(state_dim + action_dim, 512)
        self.fc2_q1 = nn.Linear(512, 256)
        self.fc3_q1 = nn.Linear(256, 1)

        self.fc1_q2 = nn.Linear(state_dim + action_dim, 512)
        self.fc2_q2 = nn.Linear(512, 256)
        self.fc3_q2 = nn.Linear(256, 1)

    def forward(self, state, action):
        x = torch.cat([state, action], dim=1)

        q1 = F.relu(self.fc1_q1(x))
        q1 = F.relu(self.fc2_q1(q1))
        q1 = self.fc3_q1(q1)

        q2 = F.relu(self.fc1_q2(x))
        q2 = F.relu(self.fc2_q2(q2))
        q2 = self.fc3_q2(q2)
        return q1, q2


class ReplayBuffer:
    """(s_t, a_t, r_t, s_{t+1}) を保存し、満杯なら古いものから上書き"""

    def __init__(self, state_dim, action_dim, BUFFER_SIZE=50000):
        self.states = np.zeros((BUFFER_SIZE, state_dim), dtype=np.float32)
        self.actions = np.zeros((BUFFER_SIZE, action_dim), dtype=np.float32)
        self.rewards = np.zeros((BUFFER_SIZE, 1), dtype=np.float32)
        self.next_states = np.zeros((BUFFER_SIZE, state_dim), dtype=np.float32)
        self.terminateds = np.zeros((BUFFER_SIZE, 1), dtype=np.float32)
        self.pos = 0
        self.size = 0
        self.BUFFER_SIZE = BUFFER_SIZE

    def add(self, state, action, reward, next_state, terminated):
        self.states[self.pos] = state
        self.actions[self.pos] = action
        self.rewards[self.pos] = reward
        self.next_states[self.pos] = next_state
        self.terminateds[self.pos] = terminated
        self.pos = (self.pos + 1) % self.BUFFER_SIZE
        self.size = min(self.size + 1, self.BUFFER_SIZE)

    def sample(self, batch_size, device="mps"):
        idx = np.random.randint(0, self.size, size=batch_size)
        return tuple(
            torch.as_tensor(x[idx], device=device)
            for x in (self.states, self.actions, self.rewards, self.next_states, self.terminateds)
        )


class GaussianNoise:
    def __init__(self, action_dim, device, sigma=0.1):
        self.action_dim = action_dim
        self.sigma = sigma
        self.device = device

    def reset(self):
        self.x = torch.zeros(self.action_dim).to(self.device)

    def sample(self):
        noise = self.sigma * torch.as_tensor(np.random.standard_normal(self.action_dim))
        return noise


class OUNoise:
    def __init__(self, action_dim, device, theta=0.15, sigma=0.2):
        self.action_dim = action_dim
        self.theta = theta
        self.sigma = sigma
        self.device = device
        self.reset()
    
    def reset(self):
        self.x = torch.zeros(self.action_dim).to(self.device)

    def sample(self):
        self.x = (
            self.x
            - self.theta * self.x
            - self.sigma * torch.as_tensor(np.random.standard_normal(self.action_dim))
        )
        return self.x

@torch.no_grad()
def soft_update(original, target, TAU=0.005):
    for p, tp in zip(original.parameters(), target.parameters()):
        tp.mul_(1.0 - TAU).add_(TAU * p)


if __name__ == "__main__":
    agent = DDPG(512, 8, "mps")
    tmp_dim = np.zeros((1, 512))
    print(agent.update(tmp_dim))