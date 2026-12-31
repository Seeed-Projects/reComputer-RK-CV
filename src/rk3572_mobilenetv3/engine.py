import threading
import time
from contextlib import ExitStack

import cv2
import numpy as np
from assets import prepare, session
from PIL import Image


def top5(scores):
    import numpy as np

    return [{"id": int(i), "score": float(scores[i])} for i in np.argsort(-scores)[:5]]


class Engine:
    def __init__(self):
        self.lock = threading.Lock()
        self.calls = self.last_inference_ms = self.last_total_ms = 0
        folder = prepare()
        with ExitStack() as stack:
            self.stack = stack
            self.infer = stack.enter_context(session(folder, "mobile"))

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
            im = im.resize(
                (w * 256 // min(w, h), h * 256 // min(w, h)), Image.Resampling.BILINEAR
            )
            x, y = round((im.width - 224) / 2), round((im.height - 224) / 2)
            crop = im.crop((x, y, x + 224, y + 224))
            rgb = (np.asarray(crop) / 255 - [0.485, 0.456, 0.406]) / [
                0.229,
                0.224,
                0.225,
            ]
            values = self.infer(np.float32(rgb.transpose(2, 0, 1)[None]))[0]
            p = np.exp(values.astype(float).reshape(1000) - values.max())
            result = top5(p / p.sum())
            self.calls += 1
            self.last_total_ms = (time.perf_counter() - begin) * 1000
            self.last_inference_ms = self.infer.elapsed
            return result, dict(
                runtime_ms=self.last_inference_ms, total_ms=self.last_total_ms
            )


def draw(frame, predictions):
    for i, p in enumerate(predictions):
        cv2.putText(
            frame,
            f"#{p['id']} {p['score']:.1%}",
            (12, 26 + i * 26),
            0,
            0.7,
            (50, 220, 255),
            2,
        )
    return frame
