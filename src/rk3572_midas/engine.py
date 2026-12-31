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
            self.infer = stack.enter_context(session(folder, "depth"))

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
            rgb = np.float32(im.resize((256, 256), Image.Resampling.BICUBIC)) / 255
            values = self.infer(np.float32(rgb.transpose(2, 0, 1)[None]))[0]
            depth = values.reshape(256, 256).astype(np.float32)
            info = dict(minimum=float(depth.min()), maximum=float(depth.max()))
            mask = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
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
    frame = cv2.resize(
        cv2.applyColorMap(mask, cv2.COLORMAP_INFERNO), frame.shape[1::-1]
    )
    return frame
