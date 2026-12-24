"""Compare the single simulator sample to the original ONNX pipeline on CPU.
Run from a checkout with RK3572_ONNX set as described in README.md.
"""
from pathlib import Path
import os
import subprocess
import sys
import types

from host_web_check import CPU, ROOT, read, require, save, sha


def iou(a, b):
    def area(box):
        return (box["x2"] - box["x1"]) * (box["y2"] - box["y1"])

    intersection = 1
    for dim in ("x", "y"):
        lo = max(a[dim + "1"], b[dim + "1"])
        hi = min(a[dim + "2"], b[dim + "2"])
        intersection *= max(0, hi - lo)
    return intersection / max(1, area(a) + area(b) - intersection)


def compare(cpu, sim):
    if "box" in cpu[0]:
        # Greedy, one-to-one same-class matching by overlap. No ground truth.
        candidates = sorted(
            ((iou(a["box"], b["box"]), i, j) for i, a in enumerate(cpu)
             for j, b in enumerate(sim) if a["class_id"] == b["class_id"]),
            reverse=True,
        )
        used_cpu, used_sim, overlaps = set(), set(), []
        for overlap, i, j in candidates:
            if overlap >= 0.5 and i not in used_cpu and j not in used_sim:
                used_cpu.add(i)
                used_sim.add(j)
                overlaps.append(round(overlap, 4))
        return dict(onnx_boxes=len(cpu), simulator_boxes=len(sim), matched=len(overlaps),
                    iou=overlaps, onnx_only=[a["class"] for i,a in enumerate(cpu) if i not in used_cpu],
                    simulator_only=[a["class"] for i,a in enumerate(sim) if i not in used_sim])
    if "class" in cpu[0]:
        def ranked(items):
            return [[a["class"], a["confidence"]] for a in items]
        return dict(onnx=ranked(cpu), simulator=ranked(sim),
                    same_first=cpu[0]["class_id"] == sim[0]["class_id"])
    return {key: {n: items[0][n] for n in ("minimum", "maximum", "valid_fraction")}
            for key, items in (("onnx", cpu), ("simulator", sim))}


def one(folder, variant):
    import cv2

    os.chdir(folder)
    sys.path.insert(0, str(folder))
    adapter = types.ModuleType("rknn3lite.api")
    adapter.RKNN3Lite = CPU
    sys.modules["rknn3lite"] = types.ModuleType("rknn3lite")
    sys.modules["rknn3lite.api"] = adapter
    meta = read(Path("project.json"))
    family = meta["family"]
    sim = Path("validation/simulator") / (variant + ".json")
    reference = read(sim)
    require(reference["variant"] == variant and not reference["hardware_inference"], "Wrong sample")
    if family in ("raft-stereo", "qaclip"):
        import special_engine as service
    else:
        import engine as service
    model = Path("model") / (variant + ".rknn")
    engine = service.Engine(model, model.with_suffix(".weight"), Path("model") / meta["labels"])
    try:
        kwargs = {}
        if family == "raft-stereo":
            frame = cv2.imread("model/xt_left.jpg")
            kwargs["right"] = cv2.imread("model/xt_right.jpg")
        elif family == "qaclip":
            src = cv2.VideoCapture("video/test.mp4")
            ok, frame = src.read()
            src.release()
            require(ok, "Missing frame")
        else:
            frame = cv2.imread("model/sample.jpg")
        preds = engine.detect(frame, **kwargs)[0]
        require(len(preds) > 0, "Empty ONNX result")
        image = service.draw(frame.copy(), preds)
        h, w = image.shape[:2]
        if w > 960:
            image = cv2.resize(image, (960, round(h * 960 / w)))
        out = Path("validation/reference")
        out.mkdir(exist_ok=True)
        jpg = out / (variant + ".jpg")
        require(cv2.imwrite(str(jpg), image), "JPEG write failed")
        save(out / (variant + ".json"), dict(
            execution="ONNX Runtime CPU sample comparison", hardware_inference=False,
            variant=variant, source=reference["source"], inputs=CPU.loaded, image_sha256=sha(jpg),
            predictions=[{k:v for k,v in item.items() if k != "visualization_png"} for item in preds],
            simulator_record_sha256=sha(sim), comparison=compare(preds, reference["predictions"])))
    finally:
        engine.release()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--one"]:
        one(Path(sys.argv[2]), sys.argv[3])
    else:
        for path in sorted(ROOT.glob("src/rk3572_*/project.json")):
            for name in read(path)["variants"]:
                if sys.argv[1:] and name not in sys.argv[1:]:
                    continue
                print("ONNX sample", name, flush=True)
                subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()),
                                "--one", str(path.parent), name], check=True)
