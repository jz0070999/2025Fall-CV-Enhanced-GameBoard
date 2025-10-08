'''
This file is the backbone that all of the other rules will use.
Must have a name and descriptor, as well as a way to validate an action happening
'''

class BaseRule:
    def __init__(self, name: str, description: str = ""):
        self.name = name
        self.description = description
        
    def validate(self, context: dict) -> dict:
        raise NotImplementedError(f"{self.__class__.__name__} must impliment validate().")
        