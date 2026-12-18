"""Live person detection on the phone stream, with event-based evidence saving.

Usage:
    python run_detection.py http://192.168.1.17:8080/video
Options: --conf 0.5  --confirm 3/5  --cooldown 10  --out events  --model yolo11n.pt
Press 'q' in the window to quit.
"""
import argparse
import json
import os
import time
from collections import deque
from datetime import datetime

import cv2

from camera import CameraStream
from detector import PersonDetector

STALE_AFTER_S = 3.0


def save_event(out_dir, frame, annotated, result):
    """Save raw + annotated frames and append one metadata record (DB-ready)."""
    now = datetime.now()
    day_dir = os.path.join(out_dir, now.strftime("%Y-%m-%d"))
    os.makedirs(day_dir, exist_ok=True)
    stem = now.strftime("%H%M%S_%f")[:-3]
    raw_path = os.path.join(day_dir, f"{stem}_raw.jpg")
    ann_path = os.path.join(day_dir, f"{stem}_annotated.jpg")
    cv2.imwrite(raw_path, frame)
    cv2.imwrite(ann_path, annotated)
    event = {
        "timestamp": now.isoformat(timespec="milliseconds"),
        "event_type": "person_confirmed",
        "person_count": result.person_count,
        "max_confidence": round(result.max_confidence, 3),
        "raw_path": raw_path,
        "annotated_path": ann_path,
    }
    with open(os.path.join(out_dir, "events.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(event) + "\n")
    return event


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("--model", default="yolo11n.pt")
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--confirm", default="3/5", help="K/N: person in K of last N frames")
    ap.add_argument("--cooldown", type=float, default=10.0,
                    help="min seconds between saved events")
    ap.add_argument("--out", default="events")
    args = ap.parse_args()

    k, n = (int(x) for x in args.confirm.split("/"))
    window = deque(maxlen=n)
    os.makedirs(args.out, exist_ok=True)

    print("Loading YOLO model (first run downloads weights)...")
    detector = PersonDetector(args.model, conf=args.conf)
    cam = CameraStream(args.url).start()

    last_id = 0
    last_save = 0.0
    last_result = None
    status, color = "WAITING FOR CAMERA", (0, 165, 255)

    while True:
        frame, fid, age, connected = cam.read()

        if frame is None or not connected:
            status, color = "CAMERA DISCONNECTED", (0, 0, 255)
            window.clear()
            blank = frame if frame is not None else None
            if blank is not None:
                cv2.putText(blank, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                cv2.imshow("AIPDD detection (q to quit)", blank)
            if cv2.waitKey(200) & 0xFF == ord("q"):
                break
            continue

        if age > STALE_AFTER_S:
            status, color = f"STALE FEED ({age:.0f}s old)", (0, 0, 255)
            window.clear()
        elif fid != last_id:           # only analyse NEW frames
            last_id = fid
            last_result = detector.detect(frame)
            if not last_result.ok:
                status, color = "INFERENCE ERROR", (0, 0, 255)
                print(f"[ERROR] {last_result.error}")
                window.clear()
            else:
                window.append(last_result.person_detected)
                confirmed = sum(window) >= k
                if confirmed:
                    status, color = "PERSON CONFIRMED", (0, 0, 255)
                    now = time.time()
                    if now - last_save >= args.cooldown:
                        ann = detector.annotate(frame, last_result)
                        ev = save_event(args.out, frame, ann, last_result)
                        last_save = now
                        print(f"[EVENT] {ev['timestamp']} persons={ev['person_count']} "
                              f"conf={ev['max_confidence']}")
                elif last_result.person_detected:
                    status, color = "person seen (confirming...)", (0, 165, 255)
                else:
                    status, color = "no person", (0, 200, 0)

        view = detector.annotate(frame, last_result) if last_result and last_result.ok else frame
        cv2.putText(view, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.imshow("AIPDD detection (q to quit)", view)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cam.stop()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
