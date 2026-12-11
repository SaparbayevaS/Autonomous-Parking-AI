
import math
import pygame

from environment.v2.parking_env import ParkingEnvironmentV2
from environment.v2 import config as cfg


SCALE = 75
PANEL_WIDTH = 300
MARGIN = 30

WIDTH = int(cfg.MAP_WIDTH * SCALE + PANEL_WIDTH + MARGIN * 2)
HEIGHT = int(cfg.MAP_HEIGHT * SCALE + MARGIN * 2)

BACKGROUND = (24, 29, 38)
GROUND = (48, 55, 65)
GRID = (75, 83, 94)
WHITE = (240, 243, 247)
GREEN = (65, 190, 120)
RED = (220, 75, 75)
BLUE = (65, 145, 235)
YELLOW = (245, 190, 65)
GRAY = (130, 140, 150)


def world_to_screen(x, y):
    sx = MARGIN + int(x * SCALE)
    sy = MARGIN + int((cfg.MAP_HEIGHT - y) * SCALE)
    return sx, sy


def draw_grid(screen):
    for x in range(int(cfg.MAP_WIDTH) + 1):
        sx = MARGIN + x * SCALE
        pygame.draw.line(
            screen, GRID,
            (sx, MARGIN),
            (sx, MARGIN + int(cfg.MAP_HEIGHT * SCALE)),
            1,
        )

    for y in range(int(cfg.MAP_HEIGHT) + 1):
        sy = MARGIN + y * SCALE
        pygame.draw.line(
            screen, GRID,
            (MARGIN, sy),
            (MARGIN + int(cfg.MAP_WIDTH * SCALE), sy),
            1,
        )


def draw_obstacles(screen):
    for x, y in cfg.OBSTACLES:
        sx, sy = world_to_screen(x, y + 1)

        rect = pygame.Rect(
            sx,
            sy,
            SCALE,
            SCALE,
        )

        pygame.draw.rect(screen, GRAY, rect, border_radius=5)
        pygame.draw.rect(
            screen, WHITE, rect,
            width=1,
            border_radius=5,
        )


def draw_goal(screen):
    sx, sy = world_to_screen(
        cfg.GOAL_X - 0.5,
        cfg.GOAL_Y + 0.5,
    )

    rect = pygame.Rect(
        sx,
        sy,
        SCALE,
        SCALE,
    )

    pygame.draw.rect(
        screen,
        (35, 105, 75),
        rect,
        border_radius=5,
    )

    pygame.draw.rect(
        screen,
        GREEN,
        rect,
        width=3,
        border_radius=5,
    )

    font = pygame.font.SysFont("Arial", 16, bold=True)
    text = font.render("P", True, WHITE)
    screen.blit(text, text.get_rect(center=rect.center))


def draw_car(screen, env):
    corners = env.get_car_corners()

    points = [
        world_to_screen(x, y)
        for x, y in corners
    ]

    pygame.draw.polygon(screen, BLUE, points)
    pygame.draw.polygon(screen, WHITE, points, 2)

    front_x = (
        env.x
        + cfg.CAR_LENGTH / 2 * math.cos(env.theta)
    )

    front_y = (
        env.y
        + cfg.CAR_LENGTH / 2 * math.sin(env.theta)
    )

    start = world_to_screen(env.x, env.y)
    end = world_to_screen(front_x, front_y)

    pygame.draw.line(
        screen,
        YELLOW,
        start,
        end,
        4,
    )


def draw_panel(screen, env, font, small_font, running):
    panel_x = MARGIN + int(cfg.MAP_WIDTH * SCALE) + 25

    title = font.render("AUTONOMOUS", True, WHITE)
    subtitle = font.render("PARKING AI V2", True, GREEN)

    screen.blit(title, (panel_x, 50))
    screen.blit(subtitle, (panel_x, 85))

    data = [
        f"Position X: {env.x:.2f}",
        f"Position Y: {env.y:.2f}",
        f"Heading: {math.degrees(env.theta):.1f} deg",
        f"Velocity: {env.velocity:.2f}",
        f"Steps: {env.steps}",
        f"Distance: {env.distance_to_goal():.2f}",
        f"Collision: {'YES' if env.is_collision() else 'NO'}",
        f"Parked: {'YES' if env.is_parked_correctly() else 'NO'}",
    ]

    y = 160

    for line in data:
        text = small_font.render(line, True, WHITE)
        screen.blit(text, (panel_x, y))
        y += 35

    controls = [
        "CONTROLS",
        "UP: Forward straight",
        "LEFT/RIGHT: Steering",
        "DOWN: Reverse straight",
        "A/D: Reverse steering",
        "SPACE: Brake",
        "R: Reset",
        "ESC: Exit",
    ]

    y += 30

    for i, line in enumerate(controls):
        color = GREEN if i == 0 else GRAY
        text = small_font.render(line, True, color)
        screen.blit(text, (panel_x, y))
        y += 30

    status = "RUNNING" if running else "FINISHED"
    status_text = font.render(status, True, GREEN if running else RED)
    screen.blit(status_text, (panel_x, HEIGHT - 75))


def main():
    pygame.init()

    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Autonomous Parking AI - V2")

    clock = pygame.time.Clock()

    font = pygame.font.SysFont("Arial", 24, bold=True)
    small_font = pygame.font.SysFont("Arial", 17)

    env = ParkingEnvironmentV2()

    trajectory = [(env.x, env.y)]
    running = True
    active = True

    while active:
        clock.tick(60)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                active = False

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    active = False

                if event.key == pygame.K_r:
                    env.reset()
                    trajectory.clear()
                    trajectory.append((env.x, env.y))
                    running = True

        keys = pygame.key.get_pressed()

        if running:
            action = None

            if keys[pygame.K_UP]:
                action = 1
            elif keys[pygame.K_LEFT]:
                action = 0
            elif keys[pygame.K_RIGHT]:
                action = 2
            elif keys[pygame.K_DOWN]:
                action = 4
            elif keys[pygame.K_a]:
                action = 3
            elif keys[pygame.K_d]:
                action = 5
            elif keys[pygame.K_SPACE]:
                action = 6

            if action is not None:
                _, _, done, info = env.step(action)

                trajectory.append((env.x, env.y))

                if done:
                    running = False

        screen.fill(BACKGROUND)

        map_rect = pygame.Rect(
            MARGIN,
            MARGIN,
            int(cfg.MAP_WIDTH * SCALE),
            int(cfg.MAP_HEIGHT * SCALE),
        )

        pygame.draw.rect(screen, GROUND, map_rect)

        draw_grid(screen)
        draw_goal(screen)
        draw_obstacles(screen)

        if len(trajectory) > 1:
            points = [
                world_to_screen(x, y)
                for x, y in trajectory
            ]

            pygame.draw.lines(
                screen,
                YELLOW,
                False,
                points,
                3,
            )

        draw_car(screen, env)

        draw_panel(
            screen,
            env,
            font,
            small_font,
            running,
        )

        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()
