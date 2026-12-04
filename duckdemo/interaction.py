"""Decision layer and virtual actuator. Time is monotonic seconds."""
import math
from gestures.core import Gate


class Interaction:
    def __init__(self, executor, threshold):
        self.gate = Gate(threshold)
        self.executor = executor

    def observe(self, label, confidence, now):
        event = self.gate.update(label, confidence, now)
        if event:
            self.executor.execute(event["event"], now)
        return event


class VirtualDuck:
    durations = {"approach": 1.6, "greet": 2., "praise": 2.2}

    def __init__(self):
        self.action = "idle"
        self.start = self.origin = self.target = 0.

    def execute(self, action, now):
        depth = self.pose(now)["depth"]
        self.origin = depth
        self.target = min(1., depth + .32) if action == "approach" else depth
        self.action, self.start = action, now

    def pose(self, now):
        age = max(0., now - self.start)
        action = self.action
        duration = self.durations.get(action, 1.)
        t = min(1., age / duration)
        depth = self.origin + (self.target-self.origin)*t*t*(3-2*t)
        if action in self.durations and t >= 1:
            action = "idle"
        envelope = math.sin(math.pi*t)
        beat = math.sin(4*math.pi*t)
        return dict(action=action, depth=depth, age=age,
                    bob=0 if action == "stop" else 2*math.sin(now*2.4),
                    wing=55*envelope + 18*beat*envelope if action == "greet" else 0,
                    sway=12*beat*envelope if action in ("praise", "approach") else 0,
                    hearts=envelope if action == "praise" else 0)
