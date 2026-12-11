
# ==========================================
# AUTONOMOUS PARKING AI
# Project configuration
# ==========================================

PROJECT_NAME = "Autonomous Parking AI"

# Warehouse/parking environment dimensions
GRID_WIDTH = 12
GRID_HEIGHT = 10
CELL_SIZE = 64

# Directions:
# 0 = North
# 1 = East
# 2 = South
# 3 = West

START_POSITION = (1, 8)
START_DIRECTION = 1

PARKING_POSITION = (10, 1)
PARKING_DIRECTION = 0

# Fixed obstacles representing parked cars
OBSTACLES = {
    (3, 2), (3, 3), (3, 4),
    (6, 4), (6, 5), (6, 6),
    (8, 7), (9, 7),
    (1, 5), (2, 5)
}

# Reinforcement Learning settings
LEARNING_RATE = 0.1
DISCOUNT_FACTOR = 0.95

EPSILON_START = 1.0
EPSILON_MIN = 0.05
EPSILON_DECAY = 0.995

TRAINING_EPISODES = 5000
MAX_STEPS_PER_EPISODE = 200

# Reward settings
STEP_PENALTY = -1.0
COLLISION_PENALTY = -25.0
PARKING_REWARD = 100.0
WRONG_PARKING_PENALTY = -5.0

# Reproducibility
RANDOM_SEEDS = [42, 123, 456, 789, 2026]

# Visualization
WINDOW_WIDTH = GRID_WIDTH * CELL_SIZE
WINDOW_HEIGHT = GRID_HEIGHT * CELL_SIZE + 100
FPS = 60
