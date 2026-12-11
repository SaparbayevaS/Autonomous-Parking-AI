
import numpy as np


class QLearningAgent:
    """
    Tabular Q-learning agent for the Autonomous Parking AI project.
    """

    def __init__(
        self,
        width,
        height,
        num_actions=4,
        learning_rate=0.1,
        discount_factor=0.95,
        epsilon=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.995,
        seed=None
    ):
        self.width = width
        self.height = height
        self.num_actions = num_actions

        self.learning_rate = learning_rate
        self.discount_factor = discount_factor

        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        self.rng = np.random.default_rng(seed)

        # Q-table: position_x, position_y, direction, action
        self.q_table = np.zeros(
            (width, height, 4, num_actions),
            dtype=np.float64
        )

    def choose_action(self, state, training=True):
        """
        Epsilon-greedy action selection.
        """
        x, y, direction = state

        if training and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.num_actions))

        q_values = self.q_table[x, y, direction]

        best_actions = np.flatnonzero(
            q_values == np.max(q_values)
        )

        return int(self.rng.choice(best_actions))

    def learn(
        self,
        state,
        action,
        reward,
        next_state,
        done
    ):
        """
        Update the Q-table using the Q-learning formula.
        """
        x, y, direction = state
        nx, ny, next_direction = next_state

        current_q = self.q_table[
            x, y, direction, action
        ]

        if done:
            target = reward
        else:
            future_q = np.max(
                self.q_table[nx, ny, next_direction]
            )

            target = (
                reward
                + self.discount_factor * future_q
            )

        self.q_table[
            x, y, direction, action
        ] = current_q + self.learning_rate * (
            target - current_q
        )

    def decay_epsilon(self):
        """
        Gradually reduce exploration.
        """
        self.epsilon = max(
            self.epsilon_min,
            self.epsilon * self.epsilon_decay
        )

    def save(self, filepath):
        np.save(filepath, self.q_table)

    def load(self, filepath):
        self.q_table = np.load(filepath)
