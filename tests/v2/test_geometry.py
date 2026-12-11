
import math

from environment.v2.parking_env import ParkingEnvironmentV2
from environment.v2 import config as cfg


def test_start_position_is_collision_free():
    env = ParkingEnvironmentV2()

    assert env.is_collision() is False


def test_car_collides_with_obstacle():
    env = ParkingEnvironmentV2()

    # Put the car directly over obstacle (3, 2)
    env.x = 3.5
    env.y = 2.5
    env.theta = 0.0

    assert env.is_collision() is True


def test_car_does_not_collide_in_free_space():
    env = ParkingEnvironmentV2()

    env.x = 5.5
    env.y = 8.5
    env.theta = 0.0

    assert env.is_collision() is False


def test_car_outside_map_is_collision():
    env = ParkingEnvironmentV2()

    # The car body extends beyond the left map boundary
    env.x = 0.2
    env.y = 8.5
    env.theta = 0.0

    assert env.is_collision() is True


def test_goal_pose_is_valid():
    env = ParkingEnvironmentV2()

    env.x = cfg.GOAL_X
    env.y = cfg.GOAL_Y
    env.theta = cfg.GOAL_THETA
    env.velocity = 0.0

    assert env.is_collision() is False
    assert env.is_parked_correctly() is True


def test_wrong_goal_angle_is_not_parked():
    env = ParkingEnvironmentV2()

    env.x = cfg.GOAL_X
    env.y = cfg.GOAL_Y
    env.theta = 0.0
    env.velocity = 0.0

    assert env.is_parked_correctly() is False


def test_angle_normalization():
    env = ParkingEnvironmentV2()

    angle = env.normalize_angle(3 * math.pi)

    assert math.isclose(angle, -math.pi, abs_tol=1e-9)
