
import config

from environment.parking_env import ParkingEnvironment


def test_reset():
    env = ParkingEnvironment(seed=42)
    state = env.reset()

    assert state == (1, 8, 1)
    assert env.steps == 0


def test_forward():
    env = ParkingEnvironment(seed=42)
    state, reward, done, info = env.step(env.FORWARD)

    assert state == (2, 8, 1)
    assert reward == config.STEP_PENALTY
    assert done is False


def test_turn_left():
    env = ParkingEnvironment(seed=42)
    state, reward, done, info = env.step(env.TURN_LEFT)

    assert state == (1, 8, 0)
    assert done is False


def test_turn_right():
    env = ParkingEnvironment(seed=42)
    state, reward, done, info = env.step(env.TURN_RIGHT)

    assert state == (1, 8, 2)
    assert done is False


def test_collision():
    env = ParkingEnvironment(seed=42)

    # Place the car immediately before obstacle (1, 5)
    env.position = (0, 5)
    env.direction = 1

    state, reward, done, info = env.step(env.FORWARD)

    assert done is True
    assert info["collision"] is True
    assert reward == config.STEP_PENALTY + config.COLLISION_PENALTY


def test_timeout():
    env = ParkingEnvironment(seed=42)
    env.steps = config.MAX_STEPS_PER_EPISODE - 1

    state, reward, done, info = env.step(env.TURN_LEFT)

    assert done is True


def test_successful_parking():
    env = ParkingEnvironment(seed=42)

    env.position = env.parking_position
    env.direction = env.parking_direction

    assert env.is_parked_correctly()


def test_wrong_parking_direction():
    env = ParkingEnvironment(seed=42)

    env.position = env.parking_position
    env.direction = (env.parking_direction + 1) % 4

    assert not env.is_parked_correctly()
