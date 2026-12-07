import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LR = 1e-4
GAMMA = 0.99
EPS_START = 1.0
EPS_END = 0.05
EPS_DECAY_STEPS = 30000
BUFFER_SIZE = 20000
BATCH_SIZE = 32
LEARN_START = 1000
TRAIN_EVERY = 4
TARGET_SYNC = 1000
EXPLORE_HOLD_PROB = 0.3
FORCE_CPU = True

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

class DQNAgent:
    def __init__(self, n_actions = 2, buffer_size = BUFFER_SIZE):
        self.n_actions = n_actions
        self.device = self._pick_device()
        self.policy = QNetwork(n_actions).to(self.device)
        self.target = QNetwork(n_actions).to(self.device)
        self.target.load_state_dict(self.policy.state_dict())
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=LR)
        self.buffer = ReplayBuffer(buffer_size)
        self.steps = 0
        self.last_loss = None
        self._sticky_left = 0
        self._sticky_action = 0

    def _pick_device(self):
        if FORCE_CPU:
            return torch.device("cpu")
        if torch.cuda.is_available():
            return torch.device("cuda:0")
        if  torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    def epsilon(self):
        frac = min(1.0, self.steps/EPS_DECAY_STEPS)
        return EPS_START + frac * (EPS_END - EPS_START)

    def _random_action(self):
        if self._sticky_left <= 0:
            if random.random() < EXPLORE_HOLD_PROB:
                self._sticky_action, self._sticky_left = 1, random.randint(3,9)
            else:
                self._sticky_action, self._sticky_left = 0, random.randint(5,25)
        self._sticky_left -= 1
        return self._sticky_action

    def act(self, obs):
        if random.random() < self.epsilon():
            return self._random_action()
        with torch.no_grad():
            x = torch.as_tensor(obs, device=self.device).unsqueeze(0)
            return int(self.policy.forward(x).argmax(dim=1).item())

    def remember(self, state, action, reward, next_state, done):
        return self.buffer.add(state, action, reward, next_state, done)

    def learn_step(self):
        self.steps += 1
        if len(self.buffer) < LEARN_START or self.steps % TRAIN_EVERY != 0:
            return
        #Get a batch
        s, a, r, s2, d = self.buffer.sample(BATCH_SIZE)
        s = torch.as_tensor(s, device=self.device)
        a = torch.as_tensor(a, device=self.device)
        r = torch.as_tensor(r, device=self.device)
        s2 = torch.as_tensor(s2, device=self.device)
        d = torch.as_tensor(d, device=self.device)

        #The prediction
        q = self.policy(s).gather(1, a.unsqueeze(1)).squeeze(1)

        #The target
        with torch.no_grad():
            best = self.policy(s2).argmax(dim=1, keepdim=True)
            q_next = self.target(s2).gather(1,best).squeeze(1)
            target = r + GAMMA * q_next * (1.0 - d)

        #Measures the error and fixes it
        loss = F.smooth_l1_loss(q, target)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 10.0)
        self.optimizer.step()
        self.last_loss = float(loss.item())
        if self.steps % TARGET_SYNC == 0:
            self.target.load_state_dict(self.policy.state_dict())

    def save(self, path):
        tmp = path + ".tmp"
        torch.save({"policy": self.policy.state_dict(),
                    "target": self.target.state_dict(),
                    "optimizer": self.optimizer.state_dict(),
                    "steps": self.steps,}, tmp)
        os.replace(tmp, path)

    def load(self, path):
        ck = torch.load(path, map_location=self.device)
        self.policy.load_state_dict(ck["policy"])
        self.target.load_state_dict(ck["target"])
        self.optimizer.load_state_dict(ck["optimizer"])
        self.steps = ck["steps"]
