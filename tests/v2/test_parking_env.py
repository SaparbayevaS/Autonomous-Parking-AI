
import math
import pytest

from environment.v2.parking_env import ParkingEnvironmentV2


def test_reset():
    env = ParkingEnvironmentV2()

    state = env.reset()

    assert state[0] == 1.5
    assert state[1] == 8.5
    assert state[2] == 0.0
    assert state[3] == 0.0


def test_forward_movement():
    env = ParkingEnvironmentV2()

    old_x = env.x

    state, reward, done, info = env.step(1)

    assert env.x > old_x
    assert math.isclose(
        env.x - old_x,
        1.2 * 0.2,
        abs_tol=1e-9,
    )
    assert done is False


def test_reverse_movement():
    env = ParkingEnvironmentV2()

    old_x = env.x

    state, reward, done, info = env.step(4)

    assert env.x < old_x


def test_left_steering():
    env = ParkingEnvironmentV2()

    state, reward, done, info = env.step(0)

    assert env.theta > 0


def test_right_steering():
    env = ParkingEnvironmentV2()

    state, reward, done, info = env.step(2)

    assert env.theta < 0


def test_brake_stops_vehicle():
    env = ParkingEnvironmentV2()

    env.step(1)
    state, reward, done, info = env.step(6)

    assert env.velocity == 0.0


def test_car_has_four_corners():
    env = ParkingEnvironmentV2()

    corners = env.get_car_corners()

    assert len(corners) == 4


def test_invalid_action():
    env = ParkingEnvironmentV2()

    with pytest.raises(ValueError):
        env.step(99)
