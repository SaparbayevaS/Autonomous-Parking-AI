
import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from environment.v2 import config as cfg


class ReplayBuffer:
    """Stores experiences for experience replay."""

    def __init__(self, capacity=50_000):
        self.memory = deque(maxlen=capacity)

    def add(self, state, action, reward, next_state, done):
        self.memory.append(
            (state, action, reward, next_state, done)
        )

    def sample(self, batch_size):
        batch = random.sample(self.memory, batch_size)

        states, actions, rewards, next_states, dones = zip(*batch)

        return (
            np.asarray(states, dtype=np.float32),
            np.asarray(actions, dtype=np.int64),
            np.asarray(rewards, dtype=np.float32),
            np.asarray(next_states, dtype=np.float32),
            np.asarray(dones, dtype=np.float32),
        )

    def __len__(self):
        return len(self.memory)


class QNetwork(nn.Module):
    """Neural network that estimates Q-values for all actions."""

    def __init__(self, state_size=8, action_size=7):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(state_size, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_size),
        )

    def forward(self, state):
        return self.network(state)


class DQNAgent:
    def __init__(
        self,
        state_size=8,
        action_size=7,
        learning_rate=0.0005,
        gamma=0.99,
        epsilon=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.995,
        batch_size=64,
        buffer_capacity=50_000,
        target_update_frequency=500,
        seed=42,
    ):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        if torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")

        self.state_size = state_size
        self.action_size = action_size

        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_frequency = target_update_frequency

        self.policy_network = QNetwork(
            state_size, action_size
        ).to(self.device)

        self.target_network = QNetwork(
            state_size, action_size
        ).to(self.device)

        self.target_network.load_state_dict(
            self.policy_network.state_dict()
        )

        self.target_network.eval()

        self.optimizer = optim.Adam(
            self.policy_network.parameters(),
            lr=learning_rate,
        )

        self.loss_function = nn.SmoothL1Loss()
        self.replay_buffer = ReplayBuffer(buffer_capacity)

        self.training_steps = 0

    @staticmethod
    def encode_state(state):
        """
        Convert the continuous environment state into
        normalized features for the neural network.
        """

        x, y, theta, velocity = state

        dx = (cfg.GOAL_X - x) / cfg.MAP_WIDTH
        dy = (cfg.GOAL_Y - y) / cfg.MAP_HEIGHT

        angle_error = (
            (cfg.GOAL_THETA - theta + np.pi) % (2 * np.pi)
        ) - np.pi

        return np.array(
            [
                x / cfg.MAP_WIDTH,
                y / cfg.MAP_HEIGHT,
                np.sin(theta),
                np.cos(theta),
                velocity / cfg.VEHICLE_SPEED,
                dx,
                dy,
                angle_error / np.pi,
            ],
            dtype=np.float32,
        )

    def select_action(self, state, training=True):
        """Choose an action using epsilon-greedy exploration."""

        if training and random.random() < self.epsilon:
            return random.randrange(self.action_size)

        encoded_state = self.encode_state(state)

        state_tensor = torch.tensor(
            encoded_state,
            dtype=torch.float32,
            device=self.device,
        ).unsqueeze(0)

        with torch.no_grad():
            q_values = self.policy_network(state_tensor)

        return int(torch.argmax(q_values, dim=1).item())

    def remember(self, state, action, reward, next_state, done):
        self.replay_buffer.add(
            self.encode_state(state),
            action,
            reward,
            self.encode_state(next_state),
            done,
        )

    def train_step(self):
        """Perform one gradient update using a replay batch."""

        if len(self.replay_buffer) < self.batch_size:
            return None

        (
            states,
            actions,
            rewards,
            next_states,
            dones,
        ) = self.replay_buffer.sample(self.batch_size)

        states = torch.tensor(
            states, dtype=torch.float32, device=self.device
        )
        actions = torch.tensor(
            actions, dtype=torch.long, device=self.device
        ).unsqueeze(1)
        rewards = torch.tensor(
            rewards, dtype=torch.float32, device=self.device
        )
        next_states = torch.tensor(
            next_states, dtype=torch.float32, device=self.device
        )
        dones = torch.tensor(
            dones, dtype=torch.float32, device=self.device
        )

        current_q_values = self.policy_network(states).gather(
            1, actions
        ).squeeze(1)

        with torch.no_grad():
            next_q_values = self.target_network(
                next_states
            ).max(dim=1)[0]

            target_q_values = (
                rewards
                + self.gamma * next_q_values * (1 - dones)
            )

        loss = self.loss_function(
            current_q_values,
            target_q_values,
        )

        self.optimizer.zero_grad()
        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            self.policy_network.parameters(),
            max_norm=10.0,
        )

        self.optimizer.step()

        self.training_steps += 1

        if self.training_steps % self.target_update_frequency == 0:
            self.update_target_network()

        return float(loss.item())

    def update_target_network(self):
        self.target_network.load_state_dict(
            self.policy_network.state_dict()
        )

    def decay_epsilon(self):
        self.epsilon = max(
            self.epsilon_min,
            self.epsilon * self.epsilon_decay,
        )

    def save(self, path):
        torch.save(
            {
                "policy_network": self.policy_network.state_dict(),
                "target_network": self.target_network.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "epsilon": self.epsilon,
                "training_steps": self.training_steps,
            },
            path,
        )

    def load(self, path):
        checkpoint = torch.load(
            path,
            map_location=self.device,
            weights_only=False,
        )

        self.policy_network.load_state_dict(
            checkpoint["policy_network"]
        )
        self.target_network.load_state_dict(
            checkpoint["target_network"]
        )
        self.optimizer.load_state_dict(
            checkpoint["optimizer"]
        )

        self.epsilon = checkpoint["epsilon"]
        self.training_steps = checkpoint["training_steps"]
