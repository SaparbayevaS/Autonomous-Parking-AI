
import numpy as np

from agents.q_learning import QLearningAgent


def create_agent(seed=42):
    return QLearningAgent(
        width=12,
        height=10,
        seed=seed
    )


def test_q_table_shape():
    agent = create_agent()

    assert agent.q_table.shape == (12, 10, 4, 4)


def test_q_table_initially_zero():
    agent = create_agent()

    assert np.all(agent.q_table == 0)


def test_action_is_valid():
    agent = create_agent()

    action = agent.choose_action((1, 8, 1))

    assert action in [0, 1, 2, 3]


def test_learning_updates_q_value():
    agent = create_agent()

    state = (1, 8, 1)
    next_state = (2, 8, 1)

    agent.learn(
        state=state,
        action=0,
        reward=-1,
        next_state=next_state,
        done=False
    )

    assert agent.q_table[1, 8, 1, 0] == -0.1


def test_terminal_update():
    agent = create_agent()

    agent.learn(
        state=(1, 8, 1),
        action=0,
        reward=100,
        next_state=(10, 1, 0),
        done=True
    )

    assert agent.q_table[1, 8, 1, 0] == 10.0


def test_epsilon_decay():
    agent = create_agent()

    old_epsilon = agent.epsilon
    agent.decay_epsilon()

    assert agent.epsilon < old_epsilon


def test_epsilon_minimum():
    agent = create_agent()

    for _ in range(10000):
        agent.decay_epsilon()

    assert agent.epsilon >= agent.epsilon_min
    assert agent.epsilon == agent.epsilon_min


def test_seed_reproducibility():
    agent1 = create_agent(seed=42)
    agent2 = create_agent(seed=42)

    actions1 = [
        agent1.choose_action((1, 8, 1))
        for _ in range(20)
    ]

    actions2 = [
        agent2.choose_action((1, 8, 1))
        for _ in range(20)
    ]

    assert actions1 == actions2
