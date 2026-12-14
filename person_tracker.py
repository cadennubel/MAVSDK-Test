#!/usr/bin/env python3
"""Run the camera and YOLO in a background thread and keep the newest person position.

Run this file on its own to test the camera (step 1):
    python3 person_tracker.py
"""

import math
import threading
import time

import cv2
from ultralytics import YOLO

PIPELINE = (
    "nvv4l2camerasrc device=/dev/video0 ! "
    "video/x-raw(memory:NVMM),format=UYVY,width=1280,height=720,framerate=120/1 ! "
    "nvvidconv ! video/x-raw,format=BGRx ! "
    "videoconvert ! video/x-raw,format=BGR ! "
    "appsink drop=1 max-buffers=1"
)

ENGINE = "yolo26n.engine"
SHOW = True        # set to False when running over SSH (only used when run on its own)


class PersonTracker:
    """Reads the camera and runs YOLO in a background thread.

    latest() gives the newest person position as an offset from the image centre:
    -1.0 = left edge, 0.0 = centre, +1.0 = right edge.
    """

    def __init__(self, show=False):
        self.show = show
        self._lock = threading.Lock()
        self._offset = 0.0
        self._seen_at = None          # time.monotonic() of the last detection
        self._fps = 0.0
        self._ready = threading.Event()
        self._stop = threading.Event()
        self._error = None
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self, timeout_s=120):
        """Open the camera, load the model and run one warm-up frame.

        Raises if anything fails, so the flight script can refuse to take off.
        """
        self._thread.start()
        if not self._ready.wait(timeout_s):
            raise RuntimeError("Camera/model took too long to start")
        if self._error:
            raise RuntimeError(self._error)

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=2)

    def is_running(self):
        return self._thread.is_alive()

    def latest(self):
        """Return (offset, age_s, fps).

        age_s is how many seconds ago the person was last seen (inf if never).
        """
        with self._lock:
            if self._seen_at is None:
                return 0.0, math.inf, self._fps
            return self._offset, time.monotonic() - self._seen_at, self._fps

    def _run(self):
        try:
            model = YOLO(ENGINE)
            cap = cv2.VideoCapture(PIPELINE, cv2.CAP_GSTREAMER)
            if not cap.isOpened():
                raise RuntimeError("Camera pipeline failed to open. Check OpenCV GStreamer support.")
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("Camera opened but returned no frame")
            model(frame, verbose=False)   # the first run is slow, do it before flying
        except Exception as error:
            self._error = str(error)
            self._ready.set()
            return
        self._ready.set()

        prev = time.monotonic()
        try:
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    print("!! Camera stopped returning frames")
                    break

                results = model(frame, verbose=False, classes=[0], conf=0.5, max_det=1)

                now = time.monotonic()
                fps = 1.0 / max(now - prev, 1e-6)
                prev = now

                boxes = results[0].boxes
                half_w = frame.shape[1] / 2.0
                with self._lock:
                    self._fps = 0.9 * self._fps + 0.1 * fps   # smoothed
                    if len(boxes):
                        x1, _, x2, _ = boxes.xyxy[0].tolist()
                        self._offset = ((x1 + x2) / 2.0 - half_w) / half_w
                        self._seen_at = now

                if self.show:
                    annotated = results[0].plot()
                    h = annotated.shape[0]
                    cv2.line(annotated, (int(half_w), 0), (int(half_w), h), (0, 255, 255), 1)
                    cv2.imshow("person tracker", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
        finally:
            cap.release()
            if self.show:
                cv2.destroyAllWindows()


if __name__ == "__main__":
    tracker = PersonTracker(show=SHOW)
    print("Starting camera and model...")
    tracker.start()
    print("Running. Walk left and right in front of the camera. Ctrl+C to stop.")
    try:
        while tracker.is_running():
            offset, age, fps = tracker.latest()
            if age < 0.5:
                side = "RIGHT" if offset > 0 else "LEFT"
                print(f"offset {offset:+.2f}  person is {side:5s}  {fps:5.1f} fps")
            else:
                print(f"no person               {fps:5.1f} fps")
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        tracker.stop()
