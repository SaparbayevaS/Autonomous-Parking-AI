import sys
import math
import inspect
from pathlib import Path

import pygame
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from environment.v2.parking_env import ParkingEnvironmentV2
from agents.v2.dqn_agent import DQNAgent
from environment.v2 import config


MODEL_PATH = ROOT / "results/v2/models/best/dqn_best_seed_42.pth"

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

env = ParkingEnvironmentV2()

agent_params = inspect.signature(DQNAgent).parameters
kwargs = {}

defaults = {
    "learning_rate": 0.0003,
    "epsilon_decay": 0.997,
    "epsilon_min": 0.05,
    "gamma": 0.99,
    "batch_size": 64,
    "target_update_frequency": 500,
}

for name, value in defaults.items():
    if name in agent_params:
        kwargs[name] = value

agent = DQNAgent(**kwargs)

if hasattr(agent, "load"):
    agent.load(str(MODEL_PATH))
elif hasattr(agent, "load_model"):
    agent.load_model(str(MODEL_PATH))
else:
    raise AttributeError("DQNAgent has no load() or load_model() method")

if hasattr(agent, "epsilon"):
    agent.epsilon = 0.0

pygame.init()

SCALE = 65
PANEL = 220
WIDTH = int(config.MAP_WIDTH * SCALE) + PANEL
HEIGHT = int(config.MAP_HEIGHT * SCALE)

screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Autonomous Parking AI — DQN")
clock = pygame.time.Clock()
font = pygame.font.SysFont("Arial", 20)
small_font = pygame.font.SysFont("Arial", 15)

def get_action(state):
    for method_name in ("select_action", "choose_action", "get_action", "act"):
        method = getattr(agent, method_name, None)
        if method is None:
            continue

        try:
            result = method(state, training=False)
        except TypeError:
            try:
                result = method(state, evaluate=True)
            except TypeError:
                result = method(state)

        if isinstance(result, tuple):
            result = result[0]

        if hasattr(result, "item"):
            result = result.item()

        return int(result)

    raise AttributeError(
        "Could not find an action method in DQNAgent. "
        "Expected select_action, choose_action, get_action or act."
    )

def draw_text(text, x, y, color=(240, 240, 240), font_obj=font):
    surface = font_obj.render(str(text), True, color)
    screen.blit(surface, (x, y))

def world_to_screen(x, y):
    return int(x * SCALE), int(y * SCALE)


def draw_car(x, y, theta):
    # Направление движения: theta = 0 означает движение вправо
    cx, cy = world_to_screen(x, y)

    length = config.CAR_LENGTH * SCALE
    width = config.CAR_WIDTH * SCALE

    forward = (math.cos(theta), math.sin(theta))
    side = (-math.sin(theta), math.cos(theta))

    def point(along, across):
        return (
            int(cx + forward[0] * along + side[0] * across),
            int(cy + forward[1] * along + side[1] * across)
        )

    front = length / 2
    back = -length / 2
    half_width = width / 2

    # Основной кузов
    body = [
        point(front, -half_width),
        point(front, half_width),
        point(back, half_width),
        point(back, -half_width)
    ]
    pygame.draw.polygon(screen, (45, 125, 235), body)
    pygame.draw.polygon(screen, (210, 225, 245), body, 2)

    # Передняя часть — яркая, со стрелкой
    nose = [
        point(front, -half_width),
        point(front + 9, 0),
        point(front, half_width)
    ]
    pygame.draw.polygon(screen, (80, 220, 255), nose)

    # Лобовое стекло
    windshield = [
        point(front * 0.48, -half_width * 0.78),
        point(front * 0.48, half_width * 0.78),
        point(front * 0.05, half_width * 0.78),
        point(front * 0.05, -half_width * 0.78)
    ]
    pygame.draw.polygon(screen, (155, 215, 240), windshield)

    # Заднее стекло
    rear_window = [
        point(-front * 0.38, -half_width * 0.72),
        point(-front * 0.38, half_width * 0.72),
        point(-front * 0.65, half_width * 0.72),
        point(-front * 0.65, -half_width * 0.72)
    ]
    pygame.draw.polygon(screen, (100, 165, 205), rear_window)

    # Задняя красная полоса и фонари
    pygame.draw.line(
        screen, (235, 55, 55),
        point(back + 3, -half_width * 0.8),
        point(back + 3, half_width * 0.8), 5
    )
    for side_sign in (-1, 1):
        pygame.draw.circle(
            screen, (255, 65, 65),
            point(back + 5, side_sign * half_width * 0.65), 4
        )

    # Стрелка направления движения
    arrow_start = point(front + 8, 0)
    arrow_end = point(front + 25, 0)
    pygame.draw.line(screen, (255, 240, 90), arrow_start, arrow_end, 4)

    a1 = point(front + 16, -7)
    a2 = point(front + 16, 7)
    pygame.draw.line(screen, (255, 240, 90), arrow_end, a1, 3)
    pygame.draw.line(screen, (255, 240, 90), arrow_end, a2, 3)

def draw_scene(state, steps, reward, done, info):
    screen.fill((35, 39, 44))

    for x in range(int(config.MAP_WIDTH) + 1):
        pygame.draw.line(
            screen, (65, 70, 76),
            (x * SCALE, 0), (x * SCALE, HEIGHT)
        )

    for y in range(int(config.MAP_HEIGHT) + 1):
        pygame.draw.line(
            screen, (65, 70, 76),
            (0, y * SCALE), (int(config.MAP_WIDTH * SCALE), y * SCALE)
        )

    for ox, oy in config.OBSTACLES:
        pygame.draw.rect(
            screen, (180, 75, 65),
            (ox * SCALE, oy * SCALE, SCALE, SCALE)
        )

    gx, gy = config.GOAL_X, config.GOAL_Y
    goal_rect = pygame.Rect(
        int((gx - 0.8) * SCALE),
        int((gy - 0.55) * SCALE),
        int(1.6 * SCALE),
        int(1.1 * SCALE)
    )
    pygame.draw.rect(screen, (45, 155, 85), goal_rect, 3)

    x, y, theta, velocity = state
    draw_car(x, y, theta)

    panel_x = int(config.MAP_WIDTH * SCALE) + 15
    pygame.draw.rect(
        screen, (24, 27, 32),
        (int(config.MAP_WIDTH * SCALE), 0, PANEL, HEIGHT)
    )

    draw_text("AUTONOMOUS", panel_x, 25)
    draw_text("PARKING AI", panel_x, 52)
    pygame.draw.line(
        screen, (100, 105, 115),
        (panel_x, 85), (WIDTH - 15, 85), 2
    )

    draw_text(f"Steps: {steps}", panel_x, 110)
    draw_text(f"Reward: {reward:.1f}", panel_x, 145)
    draw_text(f"X: {x:.2f}", panel_x, 190)
    draw_text(f"Y: {y:.2f}", panel_x, 220)
    draw_text(f"Angle: {math.degrees(theta):.1f}", panel_x, 250)
    draw_text(f"Velocity: {velocity:.2f}", panel_x, 280)

    if done:
        success = bool(info.get("success", False))
        message = "PARKED!" if success else "EPISODE ENDED"
        color = (70, 220, 120) if success else (240, 100, 90)
        draw_text(message, panel_x, 350, color)

    draw_text("R - restart", panel_x, HEIGHT - 65, (190, 195, 205), small_font)
    draw_text("ESC - exit", panel_x, HEIGHT - 40, (190, 195, 205), small_font)

state = env.reset()
if isinstance(state, tuple) and len(state) == 2 and isinstance(state[1], dict):
    state = state[0]

steps = 0
total_reward = 0.0
done = False
info = {}
paused = False
running = True

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                running = False
            elif event.key == pygame.K_r:
                state = env.reset()
                if isinstance(state, tuple) and len(state) == 2 and isinstance(state[1], dict):
                    state = state[0]
                steps = 0
                total_reward = 0.0
                done = False
                info = {}
            elif event.key == pygame.K_SPACE:
                paused = not paused

    if not paused and not done:
        action = get_action(state)
        result = env.step(action)

        if len(result) == 5:
            next_state, reward, terminated, truncated, info = result
            done = terminated or truncated
        else:
            next_state, reward, done, info = result

        state = next_state
        total_reward += float(reward)
        steps += 1

    draw_scene(state, steps, total_reward, done, info)

    if paused:
        draw_text("PAUSED — SPACE to continue", 20, HEIGHT - 30)

    pygame.display.flip()
    clock.tick(3 if done else 4)

pygame.quit()
print("Visualization closed.")
