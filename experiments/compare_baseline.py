
import os
from collections import deque

import numpy as np
import pandas as pd

from config import (
    GRID_WIDTH,
    GRID_HEIGHT,
    START_POSITION,
    START_DIRECTION,
    PARKING_POSITION,
    PARKING_DIRECTION,
    OBSTACLES,
    RANDOM_SEEDS,
    MAX_STEPS_PER_EPISODE,
)

from environment.parking_env import ParkingEnvironment
from agents.q_learning import QLearningAgent


ACTIONS = [0, 1, 2, 3]

DIRECTIONS = [
    (0, -1),
    (1, 0),
    (0, 1),
    (-1, 0),
]


def get_next_state(state, action):
    x, y, direction = state

    if action == 2:
        return x, y, (direction - 1) % 4

    if action == 3:
        return x, y, (direction + 1) % 4

    dx, dy = DIRECTIONS[direction]
    movement = 1 if action == 0 else -1

    nx = x + dx * movement
    ny = y + dy * movement

    if not (0 <= nx < GRID_WIDTH and 0 <= ny < GRID_HEIGHT):
        return None

    if (nx, ny) in OBSTACLES:
        return None

    return nx, ny, direction


def bfs_shortest_path():
    start = (*START_POSITION, START_DIRECTION)
    goal = (*PARKING_POSITION, PARKING_DIRECTION)

    queue = deque([(start, [])])
    visited = {start}

    while queue:
        state, path = queue.popleft()

        if state == goal:
            return path

        for action in ACTIONS:
            next_state = get_next_state(state, action)

            if next_state is None:
                continue

            if next_state not in visited:
                visited.add(next_state)
                queue.append(
                    (next_state, path + [action])
                )

    return None


def evaluate_bfs(path, episodes=100):
    if path is None:
        return {
            "success_rate": 0.0,
            "collision_rate": 0.0,
            "average_steps": 0.0,
            "average_reward": 0.0,
        }

    env = ParkingEnvironment(seed=42)

    successes = 0
    total_steps = 0
    total_rewards = []

    for _ in range(episodes):
        env.reset()
        total_reward = 0

        for action in path:
            _, reward, done, info = env.step(action)
            total_reward += reward

            if done:
                if info["parked"]:
                    successes += 1
                break

        total_steps += env.steps
        total_rewards.append(total_reward)

    return {
        "success_rate": successes / episodes,
        "collision_rate": 0.0,
        "average_steps": total_steps / episodes,
        "average_reward": float(np.mean(total_rewards)),
    }


def evaluate_q_learning(seed, episodes=100):
    agent = QLearningAgent(
        width=GRID_WIDTH,
        height=GRID_HEIGHT,
        epsilon=0.0,
        seed=seed,
    )

    agent.load(f"results/data/q_table_seed_{seed}.npy")

    env = ParkingEnvironment(seed=42)

    successes = 0
    collisions = 0
    total_steps = 0
    total_rewards = []

    for _ in range(episodes):
        state = env.reset()
        episode_reward = 0

        for _ in range(MAX_STEPS_PER_EPISODE):
            action = agent.choose_action(
                state,
                training=False,
            )

            state, reward, done, info = env.step(action)
            episode_reward += reward

            if info["parked"]:
                successes += 1

            if info["collision"]:
                collisions += 1

            if done:
                break

        total_steps += env.steps
        total_rewards.append(episode_reward)

    return {
        "success_rate": successes / episodes,
        "collision_rate": collisions / episodes,
        "average_steps": total_steps / episodes,
        "average_reward": float(np.mean(total_rewards)),
    }


def main():
    os.makedirs("results/data", exist_ok=True)

    path = bfs_shortest_path()

    if path is None:
        print("BFS could not find a valid parking route.")
        return

    print("BFS shortest path:")
    print("Actions:", path)
    print("Number of actions:", len(path))

    bfs_results = evaluate_bfs(path)

    print("\nBFS evaluation:")
    print(bfs_results)

    rows = []

    rows.append({
        "algorithm": "BFS",
        "seed": "N/A",
        **bfs_results,
    })

    for seed in RANDOM_SEEDS:
        results = evaluate_q_learning(seed)

        print(f"\nQ-learning, seed {seed}:")
        print(results)

        rows.append({
            "algorithm": "Q-learning",
            "seed": seed,
            **results,
        })

    df = pd.DataFrame(rows)

    df.to_csv(
        "results/data/baseline_comparison.csv",
        index=False,
    )

    print("\n========== BASELINE COMPARISON ==========")
    print(df.to_string(index=False))

    print("\nSaved: results/data/baseline_comparison.csv")


if __name__ == "__main__":
    main()
