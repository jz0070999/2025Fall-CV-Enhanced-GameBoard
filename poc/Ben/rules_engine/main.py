import pygame as pg
import random
from duck_hit_rule import duckhitrule

pg.init()

# window
WIDTH, HEIGHT = 400, 400
WIN = pg.display.set_mode((WIDTH, HEIGHT))
pg.display.set_caption("Duck Hunt Rule Demo")

WHITE = (255, 255, 255)
GREEN = (0, 200, 0)
RED = (200, 0, 0)
BLACK = (0, 0, 0)

font = pg.font.SysFont("arial", 24)

score = 0
result_text = ""
duck_radius = 20
duck_position = [random.randint(duck_radius, WIDTH - duck_radius), random.randint(duck_radius, HEIGHT - duck_radius)]

rule = duckhitrule()

running = True
clock = pg.time.Clock()

while running:
    clock.tick(60)
    WIN.fill(WHITE)

    pg.draw.circle(WIN, GREEN, duck_position, duck_radius)

    score_label = font.render(f"Score: {score}", True, BLACK)
    result_label = font.render(result_text, True, RED)
    WIN.blit(score_label, (10, 10))
    WIN.blit(result_label, (10, 40))

    for event in pg.event.get():
        if event.type == pg.QUIT:
            running = False

        if event.type == pg.MOUSEBUTTONDOWN:
            click_pos = pg.mouse.get_pos()

            context = {
                "event": {"coordinates": click_pos},
                "game_state": {"ducks": {"position": duck_position, "radius": duck_radius}}
            }

            result = rule.validate(context)
            result_text = result["reason"]
            if result["valid"]:
                score += result["effects"]["score_increase"]
                duck_position = [random.randint(duck_radius, WIDTH - duck_radius), random.randint(duck_radius, HEIGHT - duck_radius)]

    pg.display.update()
    
pg.quit()