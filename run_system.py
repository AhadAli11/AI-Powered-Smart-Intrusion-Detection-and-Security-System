"""AIPDD software pipeline: camera -> YOLO -> decision -> alarm -> events/SQLite.

Usage:  python run_system.py http://192.168.1.17:8080/video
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
from hardware import SimulatedAlarm, SimulatedPIR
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
    cv2.putText(view, f"PIR(sim): {'MOTION' if pir else 'none'}   "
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
    args = ap.parse_args()

    k, n = (int(x) for x in args.confirm.split("/"))
    window = deque(maxlen=n)
    db = Database(args.db)
    stats = MinuteStats(db)
    tracker = EventTracker(args.out, args.end_gap)
    pir, alarm = SimulatedPIR(), SimulatedAlarm()

    print("Loading YOLO model...")
    detector = PersonDetector(args.model, conf=args.conf)
    cam = CameraStream(args.url).start()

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

    while True:
        frame, fid, age, connected = cam.read()
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("m"):
            pir.toggle()

        health = "OK"
        if frame is None or not connected:
            health = "CAMERA_DISCONNECTED"
        elif age > STALE_AFTER_S:
            health = "STALE_FEED"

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
            alarm.set(False)
            finish(tracker.flush())

        if frame is None:
            time.sleep(0.1)
            continue
        ok_result = last_result is not None and last_result.ok and health == "OK"
        view = detector.annotate(frame, last_result) if ok_result else frame
        draw(view, state, pir.read(), alarm.active,
             "" if health == "OK" else f"[{health}]")
        cv2.imshow(WINDOW, view)

    finish(tracker.flush())
    stats.flush()
    cam.stop()
    db.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
