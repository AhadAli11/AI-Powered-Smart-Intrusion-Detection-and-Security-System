"""Threaded camera reader: always exposes the LATEST frame, reconnects on failure."""
import threading
import time

import cv2


class CameraStream:
    def __init__(self, url, reconnect_wait=2.0):
        self.url = url
        self.reconnect_wait = reconnect_wait
        self._lock = threading.Lock()
        self._frame = None
        self._frame_time = 0.0
        self._frame_id = 0
        self._connected = False
        self._running = False
        self._thread = None

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=3)

    def _open(self):
        cap = cv2.VideoCapture(self.url)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _loop(self):
        cap = self._open()
        while self._running:
            ok, frame = cap.read()
            if not ok or frame is None:
                self._connected = False
                cap.release()
                time.sleep(self.reconnect_wait)
                cap = self._open()
                continue
            with self._lock:
                self._frame = frame
                self._frame_time = time.time()
                self._frame_id += 1
                self._connected = True
        cap.release()

    def read(self):
        """Return (frame_copy_or_None, frame_id, age_seconds, connected)."""
        with self._lock:
            if self._frame is None:
                return None, 0, float("inf"), self._connected
            return (self._frame.copy(), self._frame_id,
                    time.time() - self._frame_time, self._connected)
