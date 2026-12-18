"""Hardware interfaces for the sensor and the alarm LEDs.

Two interchangeable implementations with the same methods:
  * Simulated  : press 'm' in the video window (no Arduino needed)
  * Serial     : a real Arduino over USB (see aipdd_arduino/aipdd_arduino.ino)

sensor.read()   -> True while the sensor sees something
alarm.set(bool) -> True = alert (red LED), False = normal (green LED)
alarm.fault()   -> system fault (both LEDs blink)
"""
import threading
import time

try:
    import serial
    from serial.tools import list_ports
except ImportError:           # pyserial not installed: simulated mode still works
    serial = None
    list_ports = None


class HardwareSetupError(Exception):
    pass


# ---------------------------------------------------------------- simulated
class SimulatedPIR:
    """Press 'm' in the video window to toggle 'motion detected'."""
    label = "PIR (simulated)"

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

    def fault(self):
        self.set(False)


# ------------------------------------------------------------------- serial
def available_ports():
    if list_ports is None:
        return []
    return [f"{p.device} ({p.description})" for p in list_ports.comports()]


def find_arduino_port():
    """Best-effort search for an Arduino (genuine or CH340/FTDI clone)."""
    if list_ports is None:
        return None
    for p in list_ports.comports():
        text = f"{p.description} {p.manufacturer}".lower()
        if (p.vid in (0x2341, 0x2A03, 0x1A86, 0x0403)
                or "arduino" in text or "ch340" in text):
            return p.device
    return None


class SerialLink:
    """Owns the USB serial port in a background thread.

    * reads the Arduino's "S,0/S,1" lines (they double as a heartbeat)
    * re-sends the current LED command every 0.5 s (keeps the Arduino's watchdog happy)
    * reconnects automatically if the cable is unplugged and plugged back in
    """

    def __init__(self, port, baud=9600, heartbeat_timeout=2.0, reset_wait=2.0):
        self.port = port
        self.baud = baud
        self.heartbeat_timeout = heartbeat_timeout
        self.reset_wait = reset_wait      # opening the port reboots an Uno
        self.sensor = False
        self.last_error = None
        self._ser = None
        self._last_beat = 0.0
        self._last_tx = 0.0
        self._mode = "F"                  # until the software says otherwise
        self._dirty = True
        self._running = True
        self._lock = threading.Lock()
        threading.Thread(target=self._loop, daemon=True).start()

    @property
    def healthy(self) -> bool:
        return self._ser is not None and (time.time() - self._last_beat) < self.heartbeat_timeout

    def wait_healthy(self, timeout) -> bool:
        end = time.time() + timeout
        while time.time() < end:
            if self.healthy:
                return True
            time.sleep(0.1)
        return self.healthy

    def set_mode(self, mode: str):
        with self._lock:
            if mode != self._mode:
                self._mode = mode
                self._dirty = True

    def close(self):
        self._running = False

    def _drop(self, why):
        self.last_error = why
        self.sensor = False
        try:
            if self._ser is not None:
                self._ser.close()
        except Exception:
            pass
        self._ser = None

    def _loop(self):
        while self._running:
            if self._ser is None:
                try:
                    ser = serial.Serial(self.port, self.baud, timeout=0.1)
                    time.sleep(self.reset_wait)
                    ser.reset_input_buffer()
                    self._ser = ser
                    self._last_beat = 0.0
                    self._dirty = True
                    self.last_error = None
                except Exception as e:
                    self.last_error = f"{type(e).__name__}: {e}"
                    time.sleep(2.0)
                    continue
            try:
                line = self._ser.readline().decode("ascii", errors="ignore").strip()
                if line.startswith("S,") and line[2:] in ("0", "1"):
                    self.sensor = (line[2:] == "1")
                    self._last_beat = time.time()
                now = time.time()
                with self._lock:
                    mode, dirty, self._dirty = self._mode, self._dirty, False
                if dirty or now - self._last_tx >= 0.5:
                    self._ser.write((mode + "\n").encode("ascii"))
                    self._last_tx = now
            except Exception as e:                   # unplugged, port vanished, ...
                self._drop(f"{type(e).__name__}: {e}")
                time.sleep(1.0)
        self._drop("closed")


class SerialSensor:
    """The IR obstacle sensor, read through the Arduino."""
    label = "IR object sensor"

    def __init__(self, link: SerialLink, hold_s=1.0):
        self.link = link
        self.hold_s = hold_s              # smooths flicker, bridges YOLO's confirm delay
        self._last_on = float("-inf")

    def read(self) -> bool:
        now = time.time()
        if self.link.sensor:
            self._last_on = now
        return (now - self._last_on) < self.hold_s


class SerialAlarm:
    """Red/green LEDs on the Arduino (a buzzer can be added later)."""

    def __init__(self, link: SerialLink):
        self.link = link
        self.active = False
        self._mode = None

    def _send(self, mode):
        if mode != self._mode:
            self._mode = mode
            self.link.set_mode(mode)
            print({"A": "[ALARM] RED LED ON", "N": "[ALARM] off, GREEN LED on",
                   "F": "[ALARM] fault: LEDs blinking"}[mode])

    def set(self, active: bool):
        self.active = active
        self._send("A" if active else "N")

    def fault(self):
        self.active = False
        self._send("F")


def create_hardware(port=None, hold_s=1.0):
    """port None -> simulated; 'auto' -> find the Arduino; 'COM3' -> that port.
    Returns (sensor, alarm, link_or_None)."""
    if not port:
        return SimulatedPIR(), SimulatedAlarm(), None
    if serial is None:
        raise HardwareSetupError("pyserial is not installed. Run:  python -m pip install pyserial")
    if port.lower() == "auto":
        port = find_arduino_port()
        if port is None:
            seen = ", ".join(available_ports()) or "none"
            raise HardwareSetupError("No Arduino found. Is it plugged in? "
                                     f"Ports seen: {seen}. Or give it explicitly, e.g. --port COM3")
    link = SerialLink(port)
    return SerialSensor(link, hold_s), SerialAlarm(link), link
