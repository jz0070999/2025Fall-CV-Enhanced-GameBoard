import math
from .base_rule import BaseRule

def is_collision(click_pos, duck_pos, radius):
    dx = click_pos[0] - duck_pos[0]
    dy = click_pos[1] - duck_pos[1]
    return math.sqrt(dx*dx + dy*dy) <= radius

class duckhitrule(BaseRule):
    def __init__(self):
        super().__init__(name="DuckHitRule", description="Checks if the duck was hit by shot.")

    def validate(self, context):
        click = context["event"]["coordinates"]
        duck = context["game_state"]["ducks"]

        if is_collision(click, duck['position', duck["radius"]]):
            return {
                "valid": True,
                "Reason": "Duck was hit.",
                "effects": {"score_increase": 10}
            } 
        else:
            return {
                "valid": False,
                "reason": "Shot missed."
            }
