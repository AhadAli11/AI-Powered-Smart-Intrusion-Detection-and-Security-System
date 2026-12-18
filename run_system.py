"""AIPDD software pipeline: camera -> YOLO -> decision -> alarm -> events/SQLite.

Usage:  python run_system.py http://192.168.1.17:8080/video              (simulated sensor)
        python run_system.py http://192.168.1.17:8080/video --port COM3   (real Arduino)
        python run_system.py http://192.168.1.17:8080/video --port auto   (find the Arduino)
Keys in the video window:  m = toggle simulated PIR motion,  q = quit
Options: --conf 0.5  --confirm 3/5  --end-gap 3  --out events  --db aipdd.db
"""
import argparse
import time
from collections import deque
from datetime import datetime

import cv2

import decision as dec
from camera import CameraStream
from db import Database
from detector import PersonDetector
from hardware import HardwareSetupError, create_hardware
from live import LiveWriter
from tracker import EventTracker

STALE_AFTER_S = 3.0
WINDOW = "AIPDD (m = toggle PIR, q = quit)"
COLORS = {dec.NORMAL: (0, 200, 0), dec.MOTION_ONLY: (0, 165, 255),
          dec.PERSON_ONLY: (255, 150, 0), dec.ALERT: (0, 0, 255),
          dec.SYSTEM_FAULT: (0, 0, 255)}


class MinuteStats:
    """Cheap per-minute numbers that replace storing empty frames."""

    def __init__(self, db):
        self.db, self.minute = db, None
        self.n = self.with_person = 0
        self.ms = 0.0

    def add(self, result):
        m = datetime.now().strftime("%Y-%m-%d %H:%M")
        if self.minute and m != self.minute:
            self.flush()
        self.minute = m
        self.n += 1
        self.with_person += int(result.person_detected)
        self.ms += result.inference_ms

    def flush(self):
        if self.minute and self.n:
            self.db.upsert_minute(self.minute, self.n, self.with_person, self.ms / self.n)
        self.n = self.with_person = 0
        self.ms = 0.0


def draw(view, state, pir, alarm_on, health_note=""):
    color = COLORS[state]
    cv2.putText(view, f"{state}: {dec.DESCRIPTIONS[state]} {health_note}", (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    cv2.putText(view, f"SENSOR: {'DETECTED' if pir else 'none'}   "
                      f"ALARM: {'ON' if alarm_on else 'off'}", (10, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("--model", default="yolo11n.pt")
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--confirm", default="3/5")
    ap.add_argument("--end-gap", type=float, default=3.0)
    ap.add_argument("--out", default="events")
    ap.add_argument("--db", default="aipdd.db")
    ap.add_argument("--port", default=None,
                    help="Arduino serial port (COM3, auto). Omit for the simulated sensor")
    ap.add_argument("--sensor-hold", type=float, default=1.0,
                    help="seconds the sensor reading is held after the last detection")
    args = ap.parse_args()

    k, n = (int(x) for x in args.confirm.split("/"))
    window = deque(maxlen=n)
    db = Database(args.db)
    stats = MinuteStats(db)
    tracker = EventTracker(args.out, args.end_gap)
    try:
        pir, alarm, link = create_hardware(args.port, args.sensor_hold)
    except HardwareSetupError as e:
        print(f"[HARDWARE] {e}")
        db.close()
        return
    live = LiveWriter()

    print("Loading YOLO model...")
    detector = PersonDetector(args.model, conf=args.conf)
    cam = CameraStream(args.url).start()
    if link is not None:
        if link.wait_healthy(6):
            print(f"[HARDWARE] Arduino connected on {link.port}")
        else:
            print(f"[HARDWARE] No data from the Arduino on {link.port} yet "
                  f"({link.last_error or 'no heartbeat'}). Still trying; "
                  "the system shows ARDUINO_DISCONNECTED until it answers.")

    last_id, last_result, last_health = 0, None, None
    state = dec.NORMAL

    def finish(ev):
        if ev:
            db.insert_event(ev)
            print(f"[EVENT] {ev['start_ts']} {ev['decision']} "
                  f"{ev['duration_s']}s persons={ev['max_persons']} "
                  f"peak={ev['peak_confidence']}")

    def set_health(h):
        nonlocal last_health
        if h != last_health:
            db.log_health(h)
            if h != "OK":
                print(f"[HEALTH] {h}")
            last_health = h

    def snapshot(health):
        """Current status, published for the dashboard."""
        r = last_result if (last_result is not None and last_result.ok) else None
        return {"state": state, "description": dec.DESCRIPTIONS[state],
                "pir": pir.read(), "sensor_label": pir.label,
                "alarm": alarm.active, "health": health,
                "person_count": r.person_count if r else 0,
                "max_confidence": round(r.max_confidence, 3) if r else 0.0,
                "inference_ms": round(r.inference_ms, 1) if r else 0.0}

    while True:
        frame, fid, age, connected = cam.read()
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("m") and hasattr(pir, "toggle"):
            pir.toggle()

        health = "OK"
        if frame is None or not connected:
            health = "CAMERA_DISCONNECTED"
        elif age > STALE_AFTER_S:
            health = "STALE_FEED"
        if health == "OK" and link is not None and not link.healthy:
            health = "ARDUINO_DISCONNECTED"

        if health == "OK" and fid != last_id:
            last_id = fid
            last_result = detector.detect(frame)
            if not last_result.ok:
                health = "INFERENCE_ERROR"
                print(f"[ERROR] {last_result.error}")
            else:
                stats.add(last_result)
                window.append(last_result.person_detected)
                confirmed = sum(window) >= k
                state = dec.decide(pir.read(), confirmed)
                alarm.set(state == dec.ALERT)
                finish(tracker.update(time.time(), frame, last_result, confirmed,
                                      pir.read(), detector.annotate))
        elif health == "OK" and last_result is not None and not last_result.ok:
            health = "INFERENCE_ERROR"   # keep showing the fault until a good frame

        set_health(health)
        if health != "OK":
            state = dec.SYSTEM_FAULT
            window.clear()
            alarm.fault()
            finish(tracker.flush())

        if frame is None:
            live.write(None, snapshot(health))
            time.sleep(0.1)
            continue
        ok_result = last_result is not None and last_result.ok and health == "OK"
        view = detector.annotate(frame, last_result) if ok_result else frame
        live.write(view, snapshot(health))
        draw(view, state, pir.read(), alarm.active,
             "" if health == "OK" else f"[{health}]")
        cv2.imshow(WINDOW, view)

    finish(tracker.flush())
    stats.flush()
    cam.stop()
    if link is not None:
        link.close()
    db.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
