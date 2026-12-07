import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class ReplayBuffer:
    def __init__(self, capacity, shape=(4,84,84)):
        self.capacity = capacity
        self.states = np.zeros((capacity, *shape), dtype=np.uint8)
        self.next_states = np.zeros((capacity, *shape), dtype=np.uint8)
        self.actions = np.zeros(capacity,dtype=np.int64)
        self.rewards = np.zeros(capacity,dtype=np.float32)
        self.dones = np.zeros(capacity,dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add(self, state, action, reward, next_state, done):
        i = self.ptr
        self.states[i] = state
        self.next_states[i] = next_state
        self.actions[i] = action
        self.rewards[i] = reward
        self.dones[i] = float(done)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
       idx = np.random.randint(0, self.size, size=batch_size)
       return (self.states[idx], self.actions[idx],self.rewards[idx], self.next_states[idx], self.dones[idx])

    def apply_death(self, lookback, penalty):
        k = max(0, min(lookback, self.size - 1))
        self.ptr = (self.ptr - k) % self.capacity
        self.size -= k
        last = (self.ptr-1) % self.capacity
        self.rewards[last] = penalty
        self.dones[last] = 1.0

    def __len__(self):
        return self.size

class QNetwork(nn.Module):
    def __init__(self, n_actions = 2, stack = 4):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(stack, 32, kernel_size=8, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1), nn.ReLU(),
            nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Linear(7*7*64, 512), nn.ReLU(),
            nn.Linear(512, n_actions)
        )
    def forward(self, x):
        return self.head(self.conv(x.float()/ 255.0))
