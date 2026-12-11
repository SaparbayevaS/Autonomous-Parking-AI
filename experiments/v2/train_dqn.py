
import os
import csv
import random
import numpy as np
import torch
import matplotlib.pyplot as plt

from agents.v2.dqn_agent import DQNAgent
from environment.v2.parking_env import ParkingEnvironmentV2
from environment.v2 import config as cfg


SEEDS = [42, 123, 456, 789, 2026]

EPISODES = 1500
EVALUATION_EPISODES = 20
EVALUATION_INTERVAL = 50

DATA_DIR = "results/v2/data/improved"
FIGURE_DIR = "results/v2/figures/improved"
MODEL_DIR = "results/v2/models/best"

for directory in (DATA_DIR, FIGURE_DIR, MODEL_DIR):
    os.makedirs(directory, exist_ok=True)


def evaluate(agent, episodes=EVALUATION_EPISODES):
    env = ParkingEnvironmentV2()

    successes = 0
    collisions = 0
    rewards = []
    steps_list = []

    for _ in range(episodes):
        state = env.reset()
        total_reward = 0
        done = False
        info = {}

        while not done:
            action = agent.select_action(state, training=False)
            state, reward, done, info = env.step(action)
            total_reward += reward

        successes += int(info["parked"])
        collisions += int(info["collision"])
        rewards.append(total_reward)
        steps_list.append(info["steps"])

    return {
        "success_rate": successes / episodes,
        "collision_rate": collisions / episodes,
        "average_reward": float(np.mean(rewards)),
        "average_steps": float(np.mean(steps_list)),
    }


def train_seed(seed):
    print(f"\n========== SEED {seed} ==========")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    env = ParkingEnvironmentV2()
    agent = DQNAgent(
        seed=seed,
        learning_rate=0.0003,
        epsilon_decay=0.997,
        epsilon_min=0.05,
        gamma=0.99,
        batch_size=64,
        target_update_frequency=500,
    )

    episode_rewards = []
    episode_successes = []
    episode_losses = []

    best_success_rate = -1.0
    best_reward = float("-inf")
    best_episode = 0

    best_path = f"{MODEL_DIR}/dqn_best_seed_{seed}.pth"
    final_path = f"{MODEL_DIR}/dqn_final_seed_{seed}.pth"

    for episode in range(1, EPISODES + 1):
        state = env.reset()
        total_reward = 0
        done = False
        info = {}
        losses = []

        while not done:
            action = agent.select_action(state)
            next_state, reward, done, info = env.step(action)

            agent.remember(
                state, action, reward, next_state, done
            )

            loss = agent.train_step()

            if loss is not None:
                losses.append(loss)

            state = next_state
            total_reward += reward

        agent.decay_epsilon()

        episode_rewards.append(total_reward)
        episode_successes.append(int(info["parked"]))
        episode_losses.append(
            float(np.mean(losses)) if losses else 0.0
        )

        if episode % EVALUATION_INTERVAL == 0:
            metrics = evaluate(agent)

            improved = (
                metrics["success_rate"] > best_success_rate
                or (
                    metrics["success_rate"] == best_success_rate
                    and metrics["average_reward"] > best_reward
                )
            )

            if improved:
                best_success_rate = metrics["success_rate"]
                best_reward = metrics["average_reward"]
                best_episode = episode

                agent.save(best_path)

            recent_success = np.mean(
                episode_successes[-50:]
            )

            recent_reward = np.mean(
                episode_rewards[-50:]
            )

            print(
                f"Episode {episode}/{EPISODES} "
                f"| Train reward: {recent_reward:.2f} "
                f"| Train success: {recent_success:.1%} "
                f"| Eval success: {metrics['success_rate']:.1%} "
                f"| Eval reward: {metrics['average_reward']:.2f} "
                f"| Epsilon: {agent.epsilon:.3f}"
            )

    agent.save(final_path)

    # Load and evaluate the best checkpoint.
    best_agent = DQNAgent(seed=seed)
    best_agent.load(best_path)

    best_metrics = evaluate(best_agent, episodes=100)
    final_metrics = evaluate(agent, episodes=100)

    print(f"\nBest checkpoint: episode {best_episode}")
    print("Best model evaluation:", best_metrics)
    print("Final model evaluation:", final_metrics)

    return {
        "seed": seed,
        "rewards": episode_rewards,
        "successes": episode_successes,
        "losses": episode_losses,
        "best_episode": best_episode,
        "best": best_metrics,
        "final": final_metrics,
    }


def save_results(results):
    training_path = f"{DATA_DIR}/improved_training.csv"

    with open(training_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "seed", "episode", "reward", "success", "loss"
        ])

        for result in results:
            for i in range(EPISODES):
                writer.writerow([
                    result["seed"],
                    i + 1,
                    result["rewards"][i],
                    result["successes"][i],
                    result["losses"][i],
                ])

    evaluation_path = f"{DATA_DIR}/improved_evaluation.csv"

    with open(evaluation_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "seed",
            "best_episode",
            "best_success",
            "best_collision",
            "best_reward",
            "best_steps",
            "final_success",
            "final_collision",
            "final_reward",
            "final_steps",
        ])

        for result in results:
            best = result["best"]
            final = result["final"]

            writer.writerow([
                result["seed"],
                result["best_episode"],
                best["success_rate"],
                best["collision_rate"],
                best["average_reward"],
                best["average_steps"],
                final["success_rate"],
                final["collision_rate"],
                final["average_reward"],
                final["average_steps"],
            ])


def create_plots(results):
    rewards = np.array([
        result["rewards"] for result in results
    ])

    mean_rewards = rewards.mean(axis=0)
    std_rewards = rewards.std(axis=0)

    plt.figure(figsize=(10, 5))
    plt.plot(mean_rewards, label="Mean reward")
    plt.fill_between(
        range(EPISODES),
        mean_rewards - std_rewards,
        mean_rewards + std_rewards,
        alpha=0.2,
        label="Standard deviation",
    )
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.title("Improved DQN Training Rewards")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{FIGURE_DIR}/improved_rewards.png")
    plt.close()

    successes = np.array([
        result["successes"] for result in results
    ])

    window = 50

    rates = np.array([
        [
            np.mean(row[max(0, i - window + 1):i + 1])
            for i in range(EPISODES)
        ]
        for row in successes
    ])

    plt.figure(figsize=(10, 5))
    plt.plot(rates.mean(axis=0))
    plt.xlabel("Episode")
    plt.ylabel("Success rate")
    plt.title("Improved DQN Success Rate")
    plt.ylim(0, 1.05)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{FIGURE_DIR}/improved_success_rate.png")
    plt.close()


def main():
    results = []

    for seed in SEEDS:
        results.append(train_seed(seed))

    save_results(results)
    create_plots(results)

    best_rates = [
        result["best"]["success_rate"]
        for result in results
    ]

    final_rates = [
        result["final"]["success_rate"]
        for result in results
    ]

    print("\n========== IMPROVED DQN RESULTS ==========")

    print(
        "Best model success rate: "
        f"{np.mean(best_rates):.3f} "
        f"+/- {np.std(best_rates):.3f}"
    )

    print(
        "Final model success rate: "
        f"{np.mean(final_rates):.3f} "
        f"+/- {np.std(final_rates):.3f}"
    )

    print("\nResults saved in:", DATA_DIR)
    print("Models saved in:", MODEL_DIR)
    print("Figures saved in:", FIGURE_DIR)


if __name__ == "__main__":
    main()
