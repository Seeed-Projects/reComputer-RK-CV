"""Host QA build, never used to generate board benchmark or HTTP records."""

import hashlib
import json
import os
import platform
import subprocess
import sys
import threading
from pathlib import Path

repo = Path(__file__).resolve().parents[2]
root = Path(os.environ.get("RK3572_WORK", repo / "tools/rk3572/.work")).resolve()
assets = Path(os.environ.get("RK3572_ONNX", root / "assets")).resolve()
dat = root / "simulator"
dat.mkdir(parents=True, exist_ok=True)
(root / "build/mac-home/.local").mkdir(parents=True, exist_ok=True)


def sha(p):
    s = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1024**2), b""):
            s.update(b)
    return s.hexdigest()


def require(ok, why):
    if not ok:
        raise RuntimeError(why)


def test(p, name):
    import cv2
    from rknn.api import RKNN

    d = p.parent
    meta = json.loads(p.read_text())
    family = meta["family"]
    sys.path.insert(0, str(d))
    import engine

    reports = {}

    def build(key):
        info = json.loads((d / "conversion" / (key + ".json")).read_text())
        saved = [d / "model" / (key + suf) for suf in (".rknn", ".weight")]
        require(info["hashes"] == list(map(sha, saved)), key + " manifest mismatch")
        loader = RKNN()
        try:
            require(loader.load_rknn(*map(str, saved)) == 0, key + " saved model failed to load")
        finally:
            loader.release()
        onnx = assets / (key + ".onnx")
        ds = d / "conversion/calibration.txt"
        if key == "qaclip-text":
            ds = assets / "text-calibration.txt"
        require(sha(onnx) == info["onnx_sha256"], key + " ONNX differs")
        r = RKNN()
        require(r.config(**info["config"]) == 0, "config")
        require(r.load_onnx(model=str(onnx), outputs=info.get("outputs")) == 0, "ONNX load")
        require(r.build(do_quantization=True, dataset=str(ds)) == 0, "build")
        require(r.export_rknn(key + ".rknn") == 0, "export")
        actual = list(map(sha, [Path(key + s) for s in (".rknn", ".weight")]))
        reports[key] = dict(
            onnx_sha256=sha(onnx),
            packaged_sha256=info["hashes"],
            load_rknn_ok=True,
            rebuild_sha256=actual,
            weight_identical=actual[1] == info["hashes"][1],
            rknn_identical=actual[0] == info["hashes"][0],
        )
        require(r.init_runtime() == 0, "simulator start")
        return r

    special = family in ("raft-stereo", "qaclip")
    if special:
        import special_engine as lib

        lib.load_runtime = lambda path, core_mask: build(path.stem)
        for item in ("model", "project.json"):
            if not Path(item).exists():
                Path(item).symlink_to(d / item)
        e = lib.Engine(Path("model") / (name + ".rknn"), None, None)
    else:
        lib = engine
        e = lib.Engine.__new__(lib.Engine)
        e.runtime = build(name)
        e.family = family
        e.lock = threading.Lock()
        e.calls = 0
        e.metadata = meta
        e.labels = (d / "model" / meta["labels"]).read_text().splitlines()
    try:
        if family == "raft-stereo":
            left = cv2.imread("model/xt_left.jpg")
            preds = e.detect(left, right=cv2.imread("model/xt_right.jpg"))[0]
            sample = ["xt_left.jpg", "xt_right.jpg"]
        elif special:
            cap = cv2.VideoCapture(str(d / "video/test.mp4"))
            ok, left = cap.read()
            cap.release()
            require(ok, "video input")
            preds = e.detect(left)[0]
            sample = ["video/test.mp4 frame 0"]
        else:
            left = cv2.imread(str(d / "model/sample.jpg"))
            preds = e.detect(left)[0]
            sample = ["model/sample.jpg"]
        require(len(preds) > 0, "empty output")
        ids = {x["class_id"] for x in preds if "class_id" in x}
        require(
            set(meta.get("smoke_expected_ids", [])).issubset(ids), "sample class mismatch: " + str(ids)
        )
        if family == "yolo26-segment":
            require(any(x.get("segments") for x in preds), "missing polygon")
        if family == "yolo26-pose":
            require(any(len(x["keypoints"]) == 17 for x in preds), "missing keypoints")
        if family == "raft-stereo":
            v = preds[0]
            require(v["valid_fraction"] > 0 and v["maximum"] > v["minimum"], "invalid range")
        if family == "qaclip":
            require(len(preds) == len(meta["prompts"]), "prompt count")
        pic = lib.draw(left.copy(), preds)
        h, w = pic.shape[:2]
        if w > 960:
            pic = cv2.resize(pic, (960, round(h * 960 / w)))
        out = d / "validation" / "simulator"
        out.mkdir(parents=True, exist_ok=True)
        require(cv2.imwrite(str(out / (name + ".jpg")), pic), "preview")
        record = dict(
            variant=name,
            family=family,
            execution=f"{platform.system()} {platform.machine()} RKNN3 Toolkit 1.1.0 simulator",
            hardware_inference=False,
            quantization="w8a8",
            target="rk3572",
            source=sample,
            artifacts=reports,
            classes=sorted(ids),
            predictions=[{k: v for k, v in item.items() if k != "visualization_png"} for item in preds],
            status="passed",
        )
        (out / (name + ".json")).write_text(
            json.dumps(record, allow_nan=False, ensure_ascii=False, indent=2) + "\n"
        )
        print("SIMULATOR PASSED", name, flush=True)
    finally:
        e.release()


def run_one(entry):
    p, name = entry

    dest = dat / name
    dest.mkdir(exist_ok=True)
    print("START", name, flush=True)
    with (dat / (name + ".log")).open("w") as f:
        proc = subprocess.run(
            [sys.executable, "-u", str(Path(__file__).resolve()), "--single", str(p), name],
            cwd=dest,
            stdout=f,
            stderr=subprocess.STDOUT,
            env=dict(
                os.environ,
                OMP_NUM_THREADS="2",
                OPENBLAS_NUM_THREADS="1",
                VECLIB_MAXIMUM_THREADS="2",
                HOME=str(root / "build/mac-home"),
                MPLCONFIGDIR=str(root / "build/mpl"),
            ),
            timeout=2700,
        )
    return name + (" passed" if not proc.returncode else " FAILED " + str(proc.returncode))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--single"]:
        test(Path(sys.argv[2]), sys.argv[3])
        sys.exit()
    from concurrent.futures import ThreadPoolExecutor, as_completed

    jobs = []
    for p in sorted((repo / "src").glob("rk3572_*/project.json")):
        m = json.loads(p.read_text())
        if sys.argv[1:] and m["family"] not in sys.argv[1:]:
            continue
        subprocess.run([sys.executable, str(p.parent / "conversion/make_calibration.py")], check=True)
        for name in m["variants"]:
            if all(
                (p.parent / "conversion" / (key + ".json")).exists()
                for key in m.get("model_files", [name])
            ):
                jobs.append((p, name))
    jobs.sort(
        key=lambda e: (
            e[1] not in ("yolo26n", "mobilenetv2-12", "resnet50-v2-7", "raftstereo-realtime-160x240"),
            e[1],
        )
    )
    if not jobs:
        raise SystemExit("No matching project with conversion receipts")
    errors = []
    with ThreadPoolExecutor(int(os.getenv("PARALLEL", "1"))) as pool:
        for t in as_completed([pool.submit(run_one, j) for j in jobs]):
            line = t.result()
            print(line, flush=True)
            if "FAILED" in line:
                errors.append(line)
    if errors:
        raise SystemExit("Simulator errors: " + ", ".join(errors))
