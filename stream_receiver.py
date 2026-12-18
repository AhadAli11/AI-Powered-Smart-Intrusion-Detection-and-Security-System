"""Receive a live phone-camera stream (IP Webcam), show it, and save frames locally.

Usage:
    python stream_receiver.py http://<phone-ip>:8080/video
    python stream_receiver.py http://<phone-ip>:8080/video --save-every 0.5 --out captured_frames
Press 'q' in the video window to quit.
"""
import argparse
import os
import time
from datetime import datetime

import cv2

STALE_AFTER_S = 3.0      # no new frame for this long -> feed considered stale
RECONNECT_WAIT_S = 2.0   # pause between reconnect attempts


def open_stream(url):
    cap = cv2.VideoCapture(url)
    # keep the buffer small so we show the latest frame, not a delayed one
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url", help="e.g. http://192.168.43.1:8080/video")
    ap.add_argument("--out", default="captured_frames", help="folder for saved frames")
    ap.add_argument("--save-every", type=float, default=1.0,
                    help="seconds between saved frames (0 = save none)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    cap = open_stream(args.url)
    last_frame_time = time.time()
    last_save_time = 0.0
    saved = 0

    while True:
        ok, frame = cap.read()
        now = time.time()

        if not ok or frame is None:
            # camera disconnected or no frame: report and try to reconnect
            print(f"[WARN] No frame (stale for {now - last_frame_time:.1f}s). Reconnecting...")
            cap.release()
            time.sleep(RECONNECT_WAIT_S)
            cap = open_stream(args.url)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            continue

        last_frame_time = now

        # overlay timestamp so you can verify the feed is live
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(frame, stamp, (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 0), 2)

        # save a frame every N seconds (save the clean frame, before drawing)
        if args.save_every > 0 and now - last_save_time >= args.save_every:
            name = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3] + ".jpg"
            cv2.imwrite(os.path.join(args.out, name), frame)
            last_save_time = now
            saved += 1

        cv2.imshow("Phone camera stream (q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"Done. Saved {saved} frames to '{args.out}'.")


if __name__ == "__main__":
    main()
