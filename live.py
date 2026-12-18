"""Publishes live data for the dashboard.

* Video: a tiny MJPEG server (http://localhost:8765/stream) so the browser can
  play it smoothly. Frames are only encoded while someone is watching.
* Status: live/status.json (small file, swapped in atomically).
"""
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2


class _Hub:
    """Holds the newest JPEG and wakes up streaming clients."""

    def __init__(self):
        self.cond = threading.Condition()
        self.jpg = None
        self.seq = 0
        self.clients = 0

    def publish(self, jpg: bytes):
        with self.cond:
            self.jpg = jpg
            self.seq += 1
            self.cond.notify_all()

    def wait_new(self, last_seq, timeout=5.0):
        with self.cond:
            self.cond.wait_for(lambda: self.seq > last_seq, timeout)
            if self.seq > last_seq:
                return self.jpg, self.seq
            return None, last_seq


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if not self.path.startswith("/stream"):
            self.send_error(404)
            return
        hub = self.server.hub
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-cache, no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        with hub.cond:
            hub.clients += 1
        last = 0
        try:
            while True:
                jpg, last = hub.wait_new(last)
                if jpg is None:
                    continue
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n"
                                 b"Content-Length: " + str(len(jpg)).encode() + b"\r\n\r\n")
                self.wfile.write(jpg)
                self.wfile.write(b"\r\n")
        except OSError:
            pass                      # browser closed / refreshed
        finally:
            with hub.cond:
                hub.clients -= 1

    def log_message(self, *args):     # keep the terminal quiet
        pass


class LiveWriter:
    def __init__(self, out_dir="live", stream_port=8765, video_fps=15,
                 status_fps=4, max_width=800):
        self.out_dir = out_dir
        self.video_interval = 1.0 / video_fps
        self.status_interval = 1.0 / status_fps
        self.max_width = max_width
        self._last_video = self._last_status = 0.0
        self.hub = _Hub()
        os.makedirs(out_dir, exist_ok=True)
        try:
            self.server = ThreadingHTTPServer(("0.0.0.0", stream_port), _Handler)
            self.server.hub = self.hub
            self.server.daemon_threads = True
            threading.Thread(target=self.server.serve_forever, daemon=True).start()
            print(f"[LIVE] video stream on http://localhost:{stream_port}/stream")
        except OSError as e:
            self.server = None
            print(f"[LIVE] video stream disabled ({e}). Is another copy running?")

    def _write_status(self, status):
        path = os.path.join(self.out_dir, "status.json")
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({**status, "ts": time.time()}, f)
        os.replace(tmp, path)

    def write(self, frame, status: dict):
        """frame may be None (e.g. camera down): then only status is published."""
        now = time.time()
        if (frame is not None and self.server is not None and self.hub.clients > 0
                and now - self._last_video >= self.video_interval):
            self._last_video = now
            h, w = frame.shape[:2]
            if w > self.max_width:
                frame = cv2.resize(frame, (self.max_width, int(h * self.max_width / w)))
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
            if ok:
                self.hub.publish(buf.tobytes())
        if now - self._last_status >= self.status_interval:
            self._last_status = now
            try:
                self._write_status(status)
            except OSError:
                pass                  # file briefly locked on Windows: skip a tick
