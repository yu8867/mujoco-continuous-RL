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

print(torch.clip(torch.tensor([1,2,3]), -0.5, 0.5))

a = np.array([1,2,3])

print(torch.as_tensor(a))
