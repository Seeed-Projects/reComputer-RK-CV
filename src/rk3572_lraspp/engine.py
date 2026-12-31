import base64
import threading
import time
from contextlib import ExitStack

import cv2
import numpy as np
from assets import prepare, session
from PIL import Image


class Engine:
    def __init__(self):
        self.lock = threading.Lock()
        self.calls = self.last_inference_ms = self.last_total_ms = 0
        folder = prepare()
        with ExitStack() as stack:
            self.stack = stack
            self.infer = stack.enter_context(session(folder, "segment"))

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
            crop = im.resize((320, 320), Image.Resampling.BILINEAR)
            rgb = (np.asarray(crop) / 255 - [0.485, 0.456, 0.406]) / [
                0.229,
                0.224,
                0.225,
            ]
            values = self.infer(np.float32(rgb.transpose(2, 0, 1)[None]))[0]
            if values.shape not in ((1, 21, 320, 320), (1, 32, 320, 320)):
                raise ValueError(values.shape)
            mask = cv2.resize(
                values[0, :21].argmax(0).astype("uint8"),
                (w, h),
                interpolation=cv2.INTER_NEAREST,
            )
            info = dict(
                pixels={
                    str(i): int(n) for i, n in enumerate(np.bincount(mask.ravel())) if n
                }
            )
            result = [
                dict(
                    **info, png=base64.b64encode(cv2.imencode(".png", mask)[1]).decode()
                )
            ]
            self.calls += 1
            self.last_total_ms = (time.perf_counter() - begin) * 1000
            self.last_inference_ms = self.infer.elapsed
            return result, dict(
                runtime_ms=self.last_inference_ms, total_ms=self.last_total_ms
            )


def draw(frame, predictions):
    mask = cv2.imdecode(
        np.frombuffer(base64.b64decode(predictions[0]["png"]), np.uint8), 0
    )
    color = cv2.applyColorMap(mask * 12, cv2.COLORMAP_TURBO)
    frame = cv2.addWeighted(frame, 0.4, color, 0.6, 0)
    return frame
