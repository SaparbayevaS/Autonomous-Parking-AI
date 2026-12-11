
import random
import config


class ParkingEnvironment:
    """
    Grid-based autonomous parking environment.

    Directions:
        0 = North
        1 = East
        2 = South
        3 = West

    Actions:
        0 = Forward
        1 = Backward
        2 = Turn left
        3 = Turn right
    """

    FORWARD = 0
    BACKWARD = 1
    TURN_LEFT = 2
    TURN_RIGHT = 3

    ACTIONS = [FORWARD, BACKWARD, TURN_LEFT, TURN_RIGHT]

    def __init__(self, seed=None):
        self.width = config.GRID_WIDTH
        self.height = config.GRID_HEIGHT

        self.start_position = config.START_POSITION
        self.start_direction = config.START_DIRECTION

        self.parking_position = config.PARKING_POSITION
        self.parking_direction = config.PARKING_DIRECTION

        self.obstacles = set(config.OBSTACLES)

        self.rng = random.Random(seed)

        self.reset()

    def reset(self):
        """Reset the environment to the starting state."""

        self.position = self.start_position
        self.direction = self.start_direction
        self.steps = 0
        self.done = False

        return self.get_state()

    def get_state(self):
        """Return position and orientation."""

        x, y = self.position
        return (x, y, self.direction)

    def is_collision(self, position):
        """Check boundaries and obstacles."""

        x, y = position

        if not (0 <= x < self.width and 0 <= y < self.height):
            return True

        return position in self.obstacles

    def is_parked_correctly(self):
        """Check whether the car is in the correct parking pose."""

        return (
            self.position == self.parking_position
            and self.direction == self.parking_direction
        )

    def step(self, action):
        """Execute one action and return the transition."""

        if self.done:
            raise RuntimeError(
                "Episode finished. Call reset() first."
            )

        if action not in self.ACTIONS:
            raise ValueError(f"Invalid action: {action}")

        self.steps += 1

        reward = config.STEP_PENALTY
        collision = False
        parked = False

        x, y = self.position

        # Direction vectors: North, East, South, West.
        directions = [
            (0, -1),
            (1, 0),
            (0, 1),
            (-1, 0),
        ]

        if action == self.FORWARD:
            dx, dy = directions[self.direction]
            new_position = (x + dx, y + dy)

            if self.is_collision(new_position):
                collision = True
                reward += config.COLLISION_PENALTY
                self.done = True
            else:
                self.position = new_position

        elif action == self.BACKWARD:
            dx, dy = directions[self.direction]
            new_position = (x - dx, y - dy)

            if self.is_collision(new_position):
                collision = True
                reward += config.COLLISION_PENALTY
                self.done = True
            else:
                self.position = new_position

        elif action == self.TURN_LEFT:
            self.direction = (self.direction - 1) % 4

        elif action == self.TURN_RIGHT:
            self.direction = (self.direction + 1) % 4

        if not collision:
            parked = self.is_parked_correctly()

            if parked:
                reward += config.PARKING_REWARD
                self.done = True

            elif self.position == self.parking_position:
                reward += config.WRONG_PARKING_PENALTY

        if self.steps >= config.MAX_STEPS_PER_EPISODE:
            self.done = True

        info = {
            "collision": collision,
            "parked": parked,
            "position": self.position,
            "direction": self.direction,
            "steps": self.steps,
        }

        return self.get_state(), reward, self.done, info
