import threading
import time
from contextlib import ExitStack

import cv2
import numpy as np
from assets import prepare, session


def detect(image, infer, conf, iou):
    import cv2

    src = image
    if src is None:
        raise ValueError(image)
    height, width = src.shape[:2]
    frame = cv2.resize(src, (640, 640))
    outputs = infer(frame[None])
    if len(outputs) != 12:
        raise ValueError("Expected twelve YuNet heads")
    for index, value in enumerate(outputs):
        stride = (8, 16, 32)[index % 3]
        anchors = (640 // stride) ** 2
        channels = (1, 1, 4, 10)[index // 3]
        expected = (anchors, channels)
        if value.shape not in (expected, (1, *expected)):
            raise ValueError(
                f"YuNet head {index} has shape {value.shape}, expected {expected} with optional batch axis"
            )
    boxes, scores, points = [], [], []
    for i, stride in enumerate((8, 16, 32)):
        cls, obj, box, kps = [
            np.asarray(outputs[j], np.float32).reshape(-1, n)
            for j, n in zip(range(i, 12, 3), (1, 1, 4, 10))
        ]
        confidence = np.sqrt(np.clip(cls, 0, 1) * np.clip(obj, 0, 1)).ravel()
        scale = np.array([width, height]) * stride / 640
        for j in np.flatnonzero(confidence >= conf):
            grid = np.array([j % (640 // stride), j // (640 // stride)])
            center = (grid + box[j, :2]) * scale
            size = np.exp(box[j, 2:]) * scale
            boxes.append([*(center - size / 2), *size])
            scores.append(float(confidence[j]))
            points.append(((grid + kps[j].reshape(5, 2)) * scale).tolist())
    return [
        dict(xywh=boxes[j], confidence=scores[j], landmarks=points[j])
        for j in np.asarray(
            cv2.dnn.NMSBoxes(boxes, scores, conf, iou), dtype=int
        ).ravel()
    ]


class Engine:
    def __init__(self):
        self.lock = threading.Lock()
        self.calls = self.last_inference_ms = self.last_total_ms = 0
        folder = prepare()
        with ExitStack() as stack:
            self.stack = stack
            self.infer = stack.enter_context(session(folder, "yunet"))

            self.stack = stack.pop_all()

    def release(self):
        with self.lock:
            self.stack.close()

    def detect(self, frame, conf=0.6, iou=0.3):
        with self.lock:
            self.infer.elapsed = 0
            begin = time.perf_counter()
            result = detect(frame, self.infer, conf, iou)
            self.calls += 1
            self.last_total_ms = (time.perf_counter() - begin) * 1000
            self.last_inference_ms = self.infer.elapsed
            return result, dict(
                runtime_ms=self.last_inference_ms, total_ms=self.last_total_ms
            )


def draw(frame, predictions):
    for p in predictions:
        x, y, w, h = map(int, p["xywh"])
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        for pt in p["landmarks"]:
            cv2.circle(frame, tuple(map(int, pt)), 3, (0, 200, 255), -1)
    return frame
