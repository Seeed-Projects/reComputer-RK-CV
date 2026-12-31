import threading
import time
from contextlib import ExitStack

import cv2
import numpy as np
from assets import prepare, session


def tensor(image, height):
    import cv2

    h, w = image.shape[:2]
    scale = min(320 / w, height / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    x, y = ((320 - nw) // 2 if height == 320 else 0), (height - nh) // 2
    canvas = np.zeros((height, 320, 3), np.float32)
    if height == 320:
        canvas.fill(1)
    canvas[y : y + nh, x : x + nw] = cv2.resize(image, (nw, nh)) / np.float32(127.5) - 1
    return np.ascontiguousarray(canvas.transpose(2, 0, 1)[None]), (x, y, nw, nh)


def boxes(prob, region, shape):
    import cv2

    x, y, nw, nh = region
    h, w = shape[:2]
    contours, _ = cv2.findContours(
        (prob > 0.3).astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    found = []
    for c in contours:
        a, b, u, v = cv2.boundingRect(c)
        if min(u, v) < 4 or prob[b : b + v, a : a + u].mean() < 0.5:
            continue
        pad = 0.8 * u * v / (u + v)
        left = max(0, round((a - pad - x) * w / nw))
        top = max(0, round((b - pad - y) * h / nh))
        right = min(w, round((a + u + pad - x) * w / nw))
        bottom = min(h, round((b + v + pad - y) * h / nh))
        if left < right and top < bottom:
            found.append([left, top, right, bottom])
    return sorted(found, key=lambda box: (box[1], box[0]))


def decode(scores, alphabet):
    rows = scores.reshape(-1, len(alphabet))
    ids = rows.argmax(1)
    keep = (ids != 0) & (ids != np.r_[-1, ids[:-1]])
    text = "".join(alphabet[i] for i in ids[keep])
    return text, float(rows.max(1)[keep].mean()) if keep.any() else 0.0


class Engine:
    def __init__(self):
        self.lock = threading.Lock()
        self.calls = self.last_inference_ms = self.last_total_ms = 0
        folder = prepare()
        with ExitStack() as stack:
            self.stack = stack
            self.infer = stack.enter_context(session(folder, "det"))
            self.rec = self.stack.enter_context(session(folder, "rec"))
            self.alphabet = (
                [""] + (folder / "characters.txt").read_text().splitlines() + [" "]
            )
            if len(self.alphabet) != 6625:
                raise ValueError("Wrong dictionary")
            self.stack = stack.pop_all()

    def release(self):
        with self.lock:
            self.stack.close()

    def detect(self, frame, conf=0.6, iou=0.3):
        with self.lock:
            self.infer.elapsed = 0
            self.rec.elapsed = 0
            begin = time.perf_counter()
            x, region = tensor(frame, 320)
            prob = self.infer(x)[0]
            if prob.shape not in ((1, 1, 320, 320), (1, 16, 320, 320)):
                raise ValueError(prob.shape)
            result = []
            for l, t, r, b in boxes(prob[0, 0], region, frame.shape):
                crop, _ = tensor(frame[t:b, l:r], 48)
                scores = self.rec(crop)[0]
                if scores.shape != (1, 40, 6625):
                    raise ValueError(scores.shape)
                text, score = decode(scores, self.alphabet)
                result.append(dict(box=[l, t, r, b], text=text, confidence=score))
            self.calls += 1
            self.last_total_ms = (time.perf_counter() - begin) * 1000
            self.last_inference_ms = self.infer.elapsed + self.rec.elapsed
            return result, dict(
                runtime_ms=self.last_inference_ms, total_ms=self.last_total_ms
            )


def draw(frame, predictions):
    for p in predictions:
        l, t, r, b = p["box"]
        cv2.rectangle(frame, (l, t), (r, b), (0, 255, 0), 2)
        if p["text"].isascii():
            cv2.putText(frame, p["text"], (l, max(t - 4, 16)), 0, 0.6, (0, 220, 255), 2)
    return frame
