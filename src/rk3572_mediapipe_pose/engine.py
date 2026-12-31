import threading
import time
from contextlib import ExitStack

import cv2
import numpy as np
from assets import prepare, session
from PIL import Image, ImageOps


class Engine:
    def __init__(self):
        self.lock = threading.Lock()
        self.calls = self.last_inference_ms = self.last_total_ms = 0
        folder = prepare()
        with ExitStack() as stack:
            self.stack = stack
            self.infer = stack.enter_context(session(folder, "pose"))

            self.stack = stack.pop_all()

    def release(self):
        with self.lock:
            self.stack.close()

    def detect(self, frame, conf=0.6, iou=0.3):
        with self.lock:
            self.infer.elapsed = 0
            begin = time.perf_counter()
            im = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            w, h = im.size
            padded = ImageOps.pad(im, (256, 256), method=Image.Resampling.BILINEAR)
            # This export accepts NHWC memory with the Lite nchw flag.
            out = self.infer(np.float32(padded)[None] / 255)
            pts = out[0].reshape(39, 5)[:33].astype(float)
            pts[:, 3:] = 1 / (1 + np.exp(-np.clip(pts[:, 3:], -80, 80)))
            nw, nh = ImageOps.contain(im, (256, 256)).size
            pts[:, :2] = (pts[:, :2] - [(256 - nw) // 2, (256 - nh) // 2]) * [
                w / nw,
                h / nh,
            ]
            result = [dict(confidence=out[1].item(), landmarks=pts.tolist())]
            self.calls += 1
            self.last_total_ms = (time.perf_counter() - begin) * 1000
            self.last_inference_ms = self.infer.elapsed
            return result, dict(
                runtime_ms=self.last_inference_ms, total_ms=self.last_total_ms
            )


def draw(frame, predictions):
    for p in predictions:
        if p["confidence"] < 0.5:
            continue
        for x, y, z, v, s in p["landmarks"]:
            if v > 0.5:
                cv2.circle(frame, (int(x), int(y)), 4, (50, 240, 100), -1)
    return frame
