
import math

# Parking area
MAP_WIDTH = 12.0
MAP_HEIGHT = 10.0

# Vehicle dimensions (world units)
CAR_LENGTH = 1.4
CAR_WIDTH = 0.7
WHEELBASE = 1.0

# Vehicle movement
MAX_STEERING_ANGLE = math.radians(30)
VEHICLE_SPEED = 1.2
TIME_STEP = 0.2
MAX_STEPS = 400

# Initial vehicle pose
START_X = 1.5
START_Y = 8.5
START_THETA = 0.0

# Parking target
GOAL_X = 10.5
GOAL_Y = 1.5
GOAL_THETA = -math.pi / 2

# Parking tolerances
POSITION_TOLERANCE = 0.35
ANGLE_TOLERANCE = math.radians(12)

# Obstacles: grid cells converted to continuous rectangles
OBSTACLES = [
    (3, 2), (3, 3), (3, 4),
    (6, 4), (6, 5), (6, 6),
    (8, 7), (9, 7),
    (1, 5), (2, 5),
]

# Reward settings
STEP_PENALTY = -0.1
COLLISION_PENALTY = -50.0
PARKING_REWARD = 100.0
DISTANCE_REWARD_SCALE = 2.0
ANGLE_REWARD_SCALE = 0.5
