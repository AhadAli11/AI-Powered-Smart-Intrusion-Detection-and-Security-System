"""Turns per-frame 'person confirmed' signals into events with start/end,
and keeps a short in-memory pre-event buffer. Saves images only for events."""
import os
from collections import deque
from datetime import datetime

import cv2

PRE_BUFFER_SLOTS = 8        # ~2 seconds at one snapshot per 0.25 s
PRE_BUFFER_INTERVAL = 0.25
END_GAP_S = 3.0             # person must be gone this long to close the event


class EventTracker:
    def __init__(self, out_dir="events", end_gap=END_GAP_S):
        self.out_dir = out_dir
        self.end_gap = end_gap
        self.pre = deque(maxlen=PRE_BUFFER_SLOTS)
        self._last_pre = 0.0
        self.active = None

    def update(self, now, frame, result, confirmed, pir, annotate):
        """Call for every analysed frame. Returns a finished event dict or None."""
        if self.active is None and now - self._last_pre >= PRE_BUFFER_INTERVAL:
            self.pre.append(frame.copy())
            self._last_pre = now

        if confirmed:
            if self.active is None:
                self.active = {
                    "start_dt": datetime.now(), "start": now, "last_seen": now,
                    "pre": self.pre[0] if self.pre else frame.copy(),
                    "best_conf": -1.0, "best_raw": None, "best_ann": None,
                    "max_persons": 0, "pir_seen": False,
                }
            a = self.active
            a["last_seen"] = now
            a["pir_seen"] = a["pir_seen"] or pir
            a["max_persons"] = max(a["max_persons"], result.person_count)
            if result.max_confidence > a["best_conf"]:
                a["best_conf"] = result.max_confidence
                a["best_raw"] = frame.copy()
                a["best_ann"] = annotate(frame, result)
            return None

        if self.active and now - self.active["last_seen"] >= self.end_gap:
            return self._close()
        return None

    def flush(self):
        """Close any open event (e.g. on shutdown or system fault)."""
        return self._close() if self.active else None

    def _close(self):
        a, self.active = self.active, None
        end_dt = datetime.now()
        day_dir = os.path.join(self.out_dir, a["start_dt"].strftime("%Y-%m-%d"))
        os.makedirs(day_dir, exist_ok=True)
        stem = os.path.join(day_dir, a["start_dt"].strftime("%H%M%S"))
        paths = {}
        for key, img in (("pre", a["pre"]), ("raw", a["best_raw"]),
                         ("annotated", a["best_ann"])):
            p = f"{stem}_{key}.jpg"
            cv2.imwrite(p, img)
            paths[key] = p
        return {
            "start_ts": a["start_dt"].isoformat(timespec="seconds"),
            "end_ts": end_dt.isoformat(timespec="seconds"),
            "duration_s": round((end_dt - a["start_dt"]).total_seconds(), 1),
            "decision": "ALERT" if a["pir_seen"] else "PERSON_ONLY",
            "pir_seen": a["pir_seen"],
            "max_persons": a["max_persons"],
            "peak_confidence": round(a["best_conf"], 3),
            "pre_path": paths["pre"], "raw_path": paths["raw"],
            "annotated_path": paths["annotated"],
        }
