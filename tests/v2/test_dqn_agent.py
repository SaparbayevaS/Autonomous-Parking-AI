
import numpy as np
import torch

from agents.v2.dqn_agent import DQNAgent, QNetwork, ReplayBuffer
from environment.v2.parking_env import ParkingEnvironmentV2


def test_network_output_shape():
    network = QNetwork(state_size=8, action_size=7)
    sample = torch.zeros((1, 8))
    output = network(sample)

    assert output.shape == (1, 7)


def test_agent_uses_available_device():
    agent = DQNAgent()

    if torch.backends.mps.is_available():
        assert agent.device.type == "mps"
    else:
        assert agent.device.type == "cpu"


def test_encode_state():
    env = ParkingEnvironmentV2()
    agent = DQNAgent()

    encoded = agent.encode_state(env.reset())

    assert encoded.shape == (8,)
    assert np.isfinite(encoded).all()


def test_select_action():
    env = ParkingEnvironmentV2()
    agent = DQNAgent()

    action = agent.select_action(env.reset())

    assert 0 <= action < 7


def test_replay_buffer():
    buffer = ReplayBuffer(capacity=100)

    state = np.zeros(8, dtype=np.float32)

    buffer.add(state, 1, 1.0, state, False)

    assert len(buffer) == 1


def test_training_step():
    env = ParkingEnvironmentV2()
    agent = DQNAgent(batch_size=4)

    for _ in range(5):
        state = env.reset()
        action = agent.select_action(state)
        next_state, reward, done, info = env.step(action)

        agent.remember(
            state, action, reward, next_state, done
        )

    loss = agent.train_step()

    assert loss is not None
    assert np.isfinite(loss)
