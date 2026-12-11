
import os
import random

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from config import (
    RANDOM_SEEDS,
    TRAINING_EPISODES,
    MAX_STEPS_PER_EPISODE,
    LEARNING_RATE,
    DISCOUNT_FACTOR,
    EPSILON_START,
    EPSILON_MIN,
    EPSILON_DECAY,
    GRID_WIDTH,
    GRID_HEIGHT,
)

from environment.parking_env import ParkingEnvironment
from agents.q_learning import QLearningAgent


DATA_DIR = "results/data"
FIGURES_DIR = "results/figures"


def train_single_seed(seed):
    """Train one independent Q-learning agent."""

    random.seed(seed)
    np.random.seed(seed)

    env = ParkingEnvironment(seed=seed)

    agent = QLearningAgent(
        width=GRID_WIDTH,
        height=GRID_HEIGHT,
        learning_rate=LEARNING_RATE,
        discount_factor=DISCOUNT_FACTOR,
        epsilon=EPSILON_START,
        epsilon_min=EPSILON_MIN,
        epsilon_decay=EPSILON_DECAY,
        seed=seed,
    )

    episode_rewards = []
    episode_steps = []
    episode_success = []
    episode_collisions = []

    print(f"\nTraining with seed {seed}")

    for episode in range(TRAINING_EPISODES):
        state = env.reset()

        total_reward = 0
        success = False
        collision = False

        for step in range(MAX_STEPS_PER_EPISODE):
            action = agent.choose_action(state, training=True)

            next_state, reward, done, info = env.step(action)

            agent.learn(
                state,
                action,
                reward,
                next_state,
                done,
            )

            state = next_state
            total_reward += reward

            if info["parked"]:
                success = True

            if info["collision"]:
                collision = True

            if done:
                break

        agent.decay_epsilon()

        episode_rewards.append(total_reward)
        episode_steps.append(env.steps)
        episode_success.append(int(success))
        episode_collisions.append(int(collision))

        if (episode + 1) % 500 == 0:
            recent_success = np.mean(episode_success[-100:]) * 100

            print(
                f"Episode {episode + 1}/{TRAINING_EPISODES} | "
                f"Reward: {np.mean(episode_rewards[-100:]):.2f} | "
                f"Success rate: {recent_success:.1f}% | "
                f"Epsilon: {agent.epsilon:.3f}"
            )

    q_table_path = f"{DATA_DIR}/q_table_seed_{seed}.npy"
    agent.save(q_table_path)

    return {
        "seed": seed,
        "rewards": episode_rewards,
        "steps": episode_steps,
        "success": episode_success,
        "collisions": episode_collisions,
        "epsilon": agent.epsilon,
        "q_table_path": q_table_path,
    }


def evaluate_agent(agent, episodes=100):
    """Evaluate a trained agent without exploration."""

    env = ParkingEnvironment(seed=999)

    successes = 0
    collisions = 0
    total_steps = 0
    total_rewards = []

    for _ in range(episodes):
        state = env.reset()
        episode_reward = 0

        for _ in range(MAX_STEPS_PER_EPISODE):
            action = agent.choose_action(state, training=False)

            next_state, reward, done, info = env.step(action)

            state = next_state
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
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    all_runs = []
    summary = []

    for seed in RANDOM_SEEDS:
        run = train_single_seed(seed)
        all_runs.append(run)

        agent = QLearningAgent(
            width=GRID_WIDTH,
            height=GRID_HEIGHT,
            learning_rate=LEARNING_RATE,
            discount_factor=DISCOUNT_FACTOR,
            epsilon=EPSILON_MIN,
            epsilon_min=EPSILON_MIN,
            epsilon_decay=EPSILON_DECAY,
            seed=seed,
        )

        agent.load(run["q_table_path"])

        evaluation = evaluate_agent(agent)

        summary.append({
            "seed": seed,
            **evaluation,
        })

        print(f"\nEvaluation for seed {seed}:")
        for key, value in evaluation.items():
            print(f"{key}: {value:.3f}")

    # Save episode-level training data
    rows = []

    for run in all_runs:
        for episode in range(TRAINING_EPISODES):
            rows.append({
                "seed": run["seed"],
                "episode": episode + 1,
                "reward": run["rewards"][episode],
                "steps": run["steps"][episode],
                "success": run["success"][episode],
                "collision": run["collisions"][episode],
            })

    training_df = pd.DataFrame(rows)
    training_df.to_csv(
        f"{DATA_DIR}/training_results.csv",
        index=False,
    )

    # Save evaluation summary
    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(
        f"{DATA_DIR}/evaluation_summary.csv",
        index=False,
    )

    # Plot mean reward across seeds
    reward_matrix = np.array([
        run["rewards"] for run in all_runs
    ])

    mean_rewards = np.mean(reward_matrix, axis=0)
    std_rewards = np.std(reward_matrix, axis=0)

    plt.figure(figsize=(12, 6))
    plt.plot(mean_rewards, label="Mean reward")
    plt.fill_between(
        range(TRAINING_EPISODES),
        mean_rewards - std_rewards,
        mean_rewards + std_rewards,
        alpha=0.2,
        label="Standard deviation",
    )
    plt.xlabel("Episode")
    plt.ylabel("Total reward")
    plt.title("Q-learning Training Performance")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        f"{FIGURES_DIR}/training_rewards.png",
        dpi=150,
    )
    plt.close()

    # Plot rolling success rate
    success_matrix = np.array([
        run["success"] for run in all_runs
    ])

    window = 100
    rolling_success = np.array([
        [
            np.mean(row[max(0, i - window + 1):i + 1])
            for i in range(TRAINING_EPISODES)
        ]
        for row in success_matrix
    ])

    mean_success = np.mean(rolling_success, axis=0)

    plt.figure(figsize=(12, 6))
    plt.plot(mean_success * 100)
    plt.xlabel("Episode")
    plt.ylabel("Success rate (%)")
    plt.title("Rolling Parking Success Rate")
    plt.ylim(0, 100)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        f"{FIGURES_DIR}/success_rate.png",
        dpi=150,
    )
    plt.close()

    print("\n========== FINAL RESULTS ==========")
    print(summary_df.to_string(index=False))

    print("\nMean evaluation metrics:")
    print(
        summary_df[
            ["success_rate", "collision_rate", "average_steps", "average_reward"]
        ].mean()
    )

    print("\nResults saved in:")
    print(DATA_DIR)
    print(FIGURES_DIR)


if __name__ == "__main__":
    main()
