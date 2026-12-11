# Autonomous Parking AI

An autonomous vehicle parking project using Reinforcement Learning.

## 1. Project Overview

The goal is to train an agent to park a vehicle in a designated parking space while avoiding obstacles and satisfying position and orientation requirements.

The project contains two implementations:
- Q-learning in a discrete grid environment.
- Deep Q-Network (DQN) in a continuous vehicle environment.

## 2. Technologies

- Python 3.13
- PyTorch
- NumPy
- Pygame
- Matplotlib
- Pandas
- Pytest

## 3. Project Structure

- `agents/` — reinforcement learning agents
- `environment/` — parking environments
- `experiments/` — training and evaluation scripts
- `visualization/` — parking visualization
- `tests/` — automated tests
- `results/` — experiment data, plots and trained models
- `reports/` — project reports

## 4. Installation

Create a virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## 5. Run Tests

```bash
python -m pytest tests/ -v
```

## 6. Train DQN

```bash
python -m experiments.v2.train_dqn
```

The improved experiment uses five random seeds:

`42, 123, 456, 789, 2026`

## 7. Run Autonomous Parking

```bash
python experiments/v2/visualize_ai.py
```

The visualization loads the best checkpoint for seed 42.

Controls:
- `R` — restart
- `SPACE` — pause/resume
- `ESC` — exit

## 8. Experimental Results

The improved DQN experiment selected the best checkpoint for each seed.

| Metric | Mean |
|---|---:|
| Success rate | 100% |
| Collision rate | 0% |
| Reward | 94.93 |
| Steps | 66.6 |

Standard deviations:
- Reward: 0.59
- Steps: 9.29
- Success rate: 0.00

The final checkpoints achieved 40% aggregate success. This indicates training instability.

## 9. Discrete Baseline

In the separate grid-based environment:
- BFS achieved 100% success.
- Q-learning achieved 100% success across five seeds.
- Both had 17 average steps.

These results belong to the discrete environment and are not a direct comparison with continuous DQN.

## 10. Limitations

- The vehicle model is simplified.
- The map and initial position are fixed.
- Generalization to unseen maps has not been demonstrated.
- Best-checkpoint selection uses evaluation performance.
- Final-checkpoint performance varies between seeds.
- The visualization is a simulation, not a physical vehicle.

## 11. AI Use Statement

AI tools assisted with code development, debugging, documentation and explanations. The implementation was executed and tested by the student.

## 12. Individual Contribution

The student worked on environment implementation, agent development, experiments, testing, visualization and documentation.