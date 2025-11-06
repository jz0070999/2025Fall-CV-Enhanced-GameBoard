class RuleRegistry:
    def __init__(self):
        self.rules = []

    def register(self, rule):
        self.rules.append(rule)

    def get_applicable_rule(self, action: str):
        return [rule for rule in self.rules if rule.applies_to(action)]