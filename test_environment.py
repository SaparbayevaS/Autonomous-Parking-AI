
from environment.parking_env import ParkingEnvironment


def main():

    env = ParkingEnvironment(seed=42)

    print("AUTONOMOUS PARKING AI")
    print("=" * 40)

    print("\nInitial environment:")
    env.render_text()

    print("\nTesting actions:")

    test_actions = [
        env.FORWARD,
        env.FORWARD,
        env.TURN_LEFT,
        env.FORWARD,
        env.TURN_RIGHT
    ]

    for action in test_actions:

        state, reward, done, info = env.step(action)

        print(
            f"Action: {env.ACTION_NAMES[action]:12} "
            f"| State: {state} "
            f"| Reward: {reward:6.1f} "
            f"| Done: {done}"
        )

        if done:
            print("Episode finished.")
            break

    print("\nFinal environment:")
    env.render_text()


if __name__ == "__main__":
    main()
