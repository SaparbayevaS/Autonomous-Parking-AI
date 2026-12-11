
import math
import numpy as np

from environment.v2 import config as cfg


class ParkingEnvironmentV2:
    """
    Continuous autonomous parking environment.

    Actions:
        0: Forward, steer left
        1: Forward, straight
        2: Forward, steer right
        3: Reverse, steer left
        4: Reverse, straight
        5: Reverse, steer right
        6: Brake
    """

    ACTIONS = list(range(7))

    def __init__(self):
        self.obstacles = list(cfg.OBSTACLES)
        self.reset()

    @staticmethod
    def normalize_angle(angle):
        return (angle + math.pi) % (2 * math.pi) - math.pi

    @staticmethod
    def angle_difference(a, b):
        return abs(
            ParkingEnvironmentV2.normalize_angle(a - b)
        )

    def reset(self):
        self.x = cfg.START_X
        self.y = cfg.START_Y
        self.theta = cfg.START_THETA
        self.velocity = 0.0
        self.steps = 0
        self.done = False

        self.previous_distance = self.distance_to_goal()

        return self.get_state()

    def get_state(self):
        return (
            self.x,
            self.y,
            self.theta,
            self.velocity,
        )

    def distance_to_goal(self):
        return math.hypot(
            cfg.GOAL_X - self.x,
            cfg.GOAL_Y - self.y,
        )

    def get_car_corners(self):
        """Return the four corners of the oriented car rectangle."""

        half_length = cfg.CAR_LENGTH / 2
        half_width = cfg.CAR_WIDTH / 2

        local_corners = [
            (-half_length, -half_width),
            (half_length, -half_width),
            (half_length, half_width),
            (-half_length, half_width),
        ]

        cos_theta = math.cos(self.theta)
        sin_theta = math.sin(self.theta)

        corners = []

        for local_x, local_y in local_corners:
            world_x = (
                self.x
                + local_x * cos_theta
                - local_y * sin_theta
            )

            world_y = (
                self.y
                + local_x * sin_theta
                + local_y * cos_theta
            )

            corners.append((world_x, world_y))

        return corners

    @staticmethod
    def polygons_intersect(poly_a, poly_b):
        """Separating Axis Theorem for two convex polygons."""

        for polygon in (poly_a, poly_b):
            for i in range(len(polygon)):
                p1 = np.array(polygon[i])
                p2 = np.array(polygon[(i + 1) % len(polygon)])

                edge = p2 - p1
                axis = np.array([-edge[1], edge[0]])

                norm = np.linalg.norm(axis)

                if norm == 0:
                    continue

                axis = axis / norm

                projection_a = [
                    np.dot(np.array(p), axis)
                    for p in poly_a
                ]

                projection_b = [
                    np.dot(np.array(p), axis)
                    for p in poly_b
                ]

                if (
                    max(projection_a) < min(projection_b)
                    or max(projection_b) < min(projection_a)
                ):
                    return False

        return True

    def is_collision(self):
        corners = self.get_car_corners()

        # Check map boundaries
        for x, y in corners:
            if (
                x < 0
                or x > cfg.MAP_WIDTH
                or y < 0
                or y > cfg.MAP_HEIGHT
            ):
                return True

        # Check the car body against every obstacle
        for obstacle_x, obstacle_y in self.obstacles:
            obstacle = [
                (obstacle_x, obstacle_y),
                (obstacle_x + 1, obstacle_y),
                (obstacle_x + 1, obstacle_y + 1),
                (obstacle_x, obstacle_y + 1),
            ]

            if self.polygons_intersect(corners, obstacle):
                return True

        return False

    def is_parked_correctly(self):
        position_error = self.distance_to_goal()

        angle_error = self.angle_difference(
            self.theta,
            cfg.GOAL_THETA,
        )

        return (
            position_error <= cfg.POSITION_TOLERANCE
            and angle_error <= cfg.ANGLE_TOLERANCE
            and abs(self.velocity) < 1e-9
        )

    def step(self, action):
        if self.done:
            raise RuntimeError(
                "Episode finished. Call reset() first."
            )

        if action not in self.ACTIONS:
            raise ValueError(f"Invalid action: {action}")

        old_distance = self.distance_to_goal()

        # Positive steering angle means left.
        steering_angles = [
            cfg.MAX_STEERING_ANGLE,
            0.0,
            -cfg.MAX_STEERING_ANGLE,
        ]

        if action == 6:
            self.velocity = 0.0
            steering_angle = 0.0

        else:
            steering_index = action % 3
            steering_angle = steering_angles[steering_index]

            if action <= 2:
                self.velocity = cfg.VEHICLE_SPEED
            else:
                self.velocity = -cfg.VEHICLE_SPEED

        # Kinematic bicycle model
        self.x += (
            self.velocity
            * math.cos(self.theta)
            * cfg.TIME_STEP
        )

        self.y += (
            self.velocity
            * math.sin(self.theta)
            * cfg.TIME_STEP
        )

        self.theta += (
            self.velocity
            / cfg.WHEELBASE
            * math.tan(steering_angle)
            * cfg.TIME_STEP
        )

        self.theta = self.normalize_angle(self.theta)

        self.steps += 1

        reward = cfg.STEP_PENALTY
        collision = self.is_collision()
        parked = False

        if collision:
            reward += cfg.COLLISION_PENALTY
            self.done = True

        else:
            new_distance = self.distance_to_goal()

            # Reward progress toward the target
            reward += (
                old_distance - new_distance
            ) * cfg.DISTANCE_REWARD_SCALE

            # Reward better orientation
            angle_error = self.angle_difference(
                self.theta,
                cfg.GOAL_THETA,
            )

            reward -= (
                angle_error * cfg.ANGLE_REWARD_SCALE
            )

            parked = self.is_parked_correctly()

            if parked:
                reward += cfg.PARKING_REWARD
                self.done = True

        if self.steps >= cfg.MAX_STEPS:
            self.done = True

        info = {
            "collision": collision,
            "parked": parked,
            "distance_to_goal": self.distance_to_goal(),
            "steps": self.steps,
            "position": (self.x, self.y),
            "angle": self.theta,
        }

        return (
            self.get_state(),
            reward,
            self.done,
            info,
        )
