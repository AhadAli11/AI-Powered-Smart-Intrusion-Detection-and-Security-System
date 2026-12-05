"""Hardware interfaces. Simulated now; swap for Arduino/serial versions later.

Keep the same method names (read / set) when you write the real classes,
and the rest of the system will not need to change.
"""


class SimulatedPIR:
    """Press 'm' in the video window to toggle 'motion detected'."""

    def __init__(self):
        self.motion = False

    def toggle(self):
        self.motion = not self.motion

    def read(self) -> bool:
        return self.motion


class SimulatedAlarm:
    """Stands in for buzzer + red/green LEDs."""

    def __init__(self):
        self.active = False

    def set(self, active: bool):
        if active != self.active:
            self.active = active
            print("[ALARM] BUZZER + RED LED ON" if active
                  else "[ALARM] off, GREEN LED on")
