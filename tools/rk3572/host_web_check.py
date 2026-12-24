#!/usr/bin/env python3
"""Exercise production Web routes on loopback with ONNX Runtime CPU only.

    .venv/bin/python -B host_web_check.py yolo26n raftstereo-realtime-160x240
    .venv/bin/python -B host_web_check.py yolo26n-pose qaclip-vit-l14
    .venv/bin/python -B host_web_check.py --all

Use host-web/deps for the Web dependencies from the project requirements.
No RKNN model is executed. No board data or performance figures are produced.
"""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import json
import os
from pathlib import Path
import runpy
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import types
from urllib.parse import urlencode
import uuid

ROOT = Path(__file__).resolve().parents[2]
WORK = Path(os.environ.get("RK3572_WORK", ROOT / "tools/rk3572/.work")).resolve()
OUT = WORK / "host-web"
ASSETS = Path(os.environ.get("RK3572_ONNX", WORK / "assets")).resolve()
LOCAL = "127.0.0.1"
SCOPE = dict(
    execution="ONNX Runtime CPU HTTP regression",
    hardware_inference=False,
    rknn_inference=False,
    browser_automation=False,
)
sys.dont_write_bytecode = True
sys.path.insert(0, str(OUT / "deps"))


def require(ok, why):
    if not ok:
        raise RuntimeError(why)


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def sha(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


class CPU:
    """Only the model loading and inference calls are replaced in the service process."""

    loaded = {}

    def load_rknn(self, model_path, weight_path):
        import onnx
        import onnxruntime as ort

        model = Path(model_path)
        require(
            model.parent.resolve() == Path("model").resolve()
            and Path(weight_path) == model.with_suffix(".weight"),
            "Unexpected model pair",
        )
        key = model.stem
        src = ASSETS / (key + ".onnx")
        rec = read(Path("conversion") / (key + ".json"))
        digest = sha(src)
        require(rec["onnx_sha256"] == digest, f"Conversion input mismatch for {key}")
        self.config = rec["config"]
        outputs = rec.get("outputs")
        model_data = str(src)
        if outputs:
            graph = onnx.load(str(src))
            available = {name for node in graph.graph.node for name in node.output}
            require(set(outputs) <= available, "An ONNX head named in the conversion record is missing")
            del graph.graph.output[:]
            for name in outputs:
                graph.graph.output.append(
                    onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, None)
                )
            model_data = graph.SerializeToString()
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            model_data, sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.names = [i.name for i in self.session.get_inputs()]
        require(
            self.names == list(self.config["input_attrs"]), f"Input names or order mismatch for {key}"
        )
        names = [o.name for o in self.session.get_outputs()]
        require(not outputs or outputs == names, "Raw output order mismatch")
        self.loaded[key] = dict(onnx_sha256=digest, outputs=names, ort=ort.__version__)
        return 0

    def init_runtime(self, target, core_mask):
        require(target == "rk3572" and core_mask == 1, "Unexpected service configuration")
        return 0

    def inference(self, inputs, data_format=None):
        import numpy as np

        require(len(inputs) == len(self.names), "Wrong input count")
        feed = {}
        for i, (item, value) in enumerate(zip(self.session.get_inputs(), inputs)):
            attrs = self.config["input_attrs"][item.name]
            require(value.dtype == np.dtype(attrs["dtype"]), f"Input dtype mismatch: {item.name}")
            if attrs.get("layout") == "NHWC":
                require(data_format[i] == "nhwc", "Expected NHWC image")
                mean = np.asarray(self.config["mean_values"][i], np.float32)
                std = np.asarray(self.config["std_values"][i], np.float32)
                value = ((value.astype(np.float32) - mean) / std).transpose(0, 3, 1, 2)
            dtype = {
                "tensor(float)": np.float32,
                "tensor(float16)": np.float16,
                "tensor(int32)": np.int32,
                "tensor(int64)": np.int64,
            }[item.type]
            feed[item.name] = np.ascontiguousarray(value, dtype=dtype)
        output = self.session.run(None, feed)
        require(all(np.isfinite(x).all() for x in output), "Non-finite ONNX output")
        return output

    def release(self):
        self.session = None


class Loopback:
    def __init__(self, port):
        self.port = port

    def request(self, route, body=None, content_type=None, expected=200, raw=False, stream=False):
        connection = http.client.HTTPConnection(LOCAL, self.port, timeout=120)
        try:
            headers = {"Content-Type": content_type} if content_type else {}
            connection.request("GET" if body is None else "POST", route, body, headers)
            response = connection.getresponse()
            data = response.read(512) if stream else response.read()
            require(response.status == expected, f"{route}: {response.status} {data[:160]!r}")
            if raw:
                return data
            return json.loads(data)
        finally:
            connection.close()

    def upload(self, route, files, expected=200):
        token = uuid.uuid4().hex
        parts = []
        for field, name, contents in files:
            mime = "video/mp4" if name.endswith(".mp4") else "image/jpeg"
            parts.append(
                (
                    f'--{token}\r\nContent-Disposition: form-data; name="{field}"; '
                    f'filename="{name}"\r\nContent-Type: {mime}\r\n\r\n'
                ).encode()
                + contents
                + b"\r\n"
            )
        parts.append(f"--{token}--\r\n".encode())
        return self.request(route, b"".join(parts), f"multipart/form-data; boundary={token}", expected)


def check_image(data, header):
    import cv2
    import numpy as np

    require(data.startswith(header), "Incorrect image format")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    require(image is not None and image.std() > 1, "Invalid or flat image")
    return list(image.shape[:2])


def check_stereo(api, out):
    sample = api.request("/api/sample", raw=True)
    shape = check_image(sample, b"\xff\xd8")
    (out / "cpu-sample.jpg").write_bytes(sample)
    pair = [(s, f"xt_{s}.jpg", Path(f"model/xt_{s}.jpg").read_bytes()) for s in ("left", "right")]
    result = api.upload("/api/predict", pair)
    pred = result["predictions"][0]
    require(
        result["success"]
        and pred["kind"] == "disparity"
        and 0 < pred["valid_fraction"] <= 1
        and pred["maximum"] > pred["minimum"],
        "Invalid disparity result",
    )
    png = base64.b64decode(pred["visualization_png"], validate=True)
    disparity_shape = check_image(png, b"\x89PNG")
    (out / "cpu-disparity.png").write_bytes(png)
    api.upload("/api/predict", pair[:1], 422)
    api.upload("/api/predict", [pair[0], ("right", "invalid.jpg", b"invalid")], 400)
    return dict(
        sample_jpeg_hw=shape,
        disparity_png_hw=disparity_shape,
        paired_upload=True,
        valid_fraction=pred["valid_fraction"],
        missing_right_status=422,
        invalid_image_status=400,
    )


def check_preview(api, meta):
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        h = api.request("/api/health")
        if h["preview_frames"] > 0 and h["inference_count"] > 0 and h["preview_enabled"]:
            break
        require(not h["preview_error"], "Unexpected preview error")
        time.sleep(0.1)
    else:
        raise TimeoutError("No preview frame")
    jpeg = api.request("/api/snapshot", raw=True)
    snapshot = check_image(jpeg, b"\xff\xd8")
    fragment = api.request("/api/video_feed", stream=True, raw=True)
    require(b"Content-Type: image/jpeg" in fragment and b"\xff\xd8" in fragment, "Missing MJPEG")
    frame = api.request("/api/predict", b"")
    require(frame["success"] and frame["image"]["width"] > 0, "Real-time prediction failed")
    if meta["family"] == "qaclip":
        require(len(frame["predictions"]) == len(meta["prompts"]), "Incorrect prompt count")
    files = [("file", "snapshot.jpg", jpeg)]

    def predict(_):
        response = api.upload("/api/predict", files)
        require(response["success"], "Image prediction failed")
        return response["predictions"]

    reference = predict(0)
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(predict, range(8)))
    require(all(p == reference for p in results), "Concurrent predictions differ")
    # Preview overlays contain production platform labels. Retain only dimensions.
    return dict(
        snapshot_hw=snapshot,
        mjpeg=True,
        concurrent_identical_predictions=8,
        current_frame_prediction=True,
        current_frame_predictions=len(frame["predictions"]),
    )


def check_sample(api, meta):
    files = [("file", "sample.jpg", Path("model/sample.jpg").read_bytes())]
    result = api.upload(f"/api/models/{meta['family']}/predict", files)
    preds = result["predictions"]
    ids = {p["class_id"] for p in preds}
    require(result["success"] and set(meta["smoke_expected_ids"]) <= ids, f"Sample classes {ids}")
    if meta["family"] == "yolo26-pose":
        require(any(len(p["keypoints"]) == 17 for p in preds), "No 17-keypoint result")
    if meta["family"] == "yolo26-segment":
        require(any(p["segments"] for p in preds), "No polygons")
    return sorted(ids)


def offline_video(api, out, work, count, family):
    import cv2

    clip = work / "sample.mp4"
    cap = cv2.VideoCapture("video/test.mp4")
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 10, (640, 360))
    try:
        require(cap.isOpened() and writer.isOpened(), "Input video or MP4 writer unavailable")
        for _ in range(count):
            ok, frame = cap.read()
            require(ok, "Short test video")
            writer.write(cv2.resize(frame, (640, 360)))
    finally:
        writer.release()
        cap.release()
    content = clip.read_bytes()
    result = api.upload("/api/predict", [("video", clip.name, content)])
    require(
        result["success"] and result["image"] == dict(width=640, height=360), "Video prediction failed"
    )
    if family == "qaclip":
        require(
            {p["class"] for p in result["predictions"]} == {"一辆汽车", "一条公路"},
            "Updated prompts were ignored",
        )
    upload = api.upload("/api/video/upload", [("file", clip.name, content)])
    require(upload["status"] == "uploaded" and upload["filename"] == clip.name, "Upload failed")
    listing = api.request("/api/video/list")
    require(clip.name in listing["uploads"] and not listing["outputs"], "Upload listing inconsistent")
    task = api.request(
        "/api/video/analyze", urlencode({"filename": clip.name}), "application/x-www-form-urlencoded"
    )
    name = task["output_filename"]
    require(task["status"] == "started" and name == f"{clip.stem}_results.mp4", "No analysis job")
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        status = api.request("/api/video/status")
        if not status["is_processing"]:
            break
        time.sleep(0.1)
    require(
        not status["is_processing"] and status["progress"] == 100 and not status["error"],
        f"Offline analysis failed: {status}",
    )
    require(name in api.request("/api/video/list")["outputs"], "No result in file list")
    data = api.request("/api/video/download/" + name, raw=True)
    require(
        data != content and data == (work / "workspace/outputs" / name).read_bytes(), "Download mismatch"
    )
    path = out / "cpu-video-result.mp4"
    path.write_bytes(data)
    downloaded = cv2.VideoCapture(str(path))
    decoded = 0
    try:
        while True:
            ok, frame = downloaded.read()
            if not ok:
                break
            require(frame.shape[:2] == (360, 640), "Incorrect output resolution")
            decoded += 1
    finally:
        downloaded.release()
    require(decoded == count, "Decoded frame count differs from upload")
    return dict(
        video_source="video/test.mp4",
        video_frame_prediction=True,
        upload=True,
        listed=True,
        progress=status["progress"],
        download=True,
        uploaded_frames=count,
        decoded_frames=decoded,
        output_hw=[360, 640],
        downloaded_sha256=sha(path),
    )


def check(api, meta, variant, mode, out, work, count):
    html = api.request("/", raw=True)
    require(html == Path("index.html").read_bytes(), "Wrong HTML served")
    health = api.request("/api/health")
    require(health["status"] == "ok" and health["model"] == variant, "Incorrect health or variant")
    start = health["inference_count"]
    report = dict(index_html=True, health_ok=True)
    if mode == "stereo":
        report.update(check_stereo(api, out))
    elif mode == "preview":
        report.update(check_preview(api, meta))
    else:
        require(
            health["preview_enabled"] is False and health["preview_frames"] == 0 and start == 0,
            "Preview unexpectedly active with camera disabled",
        )
        require(b"Local Video Analysis" in html, "Missing local video analysis tab")
        api.request("/api/video_feed", expected=409, stream=True, raw=True)
        api.request("/api/snapshot", expected=503)
        api.request("/api/predict", b"", expected=503)
        api.request("/api/config", b'{"obj_thresh":2}', "application/json", expected=422)
        api.upload("/api/predict", [("file", "bad.jpg", b"invalid")], 400)
        report.update(
            preview_enabled=False,
            disabled_feed_status=409,
            disabled_snapshot_status=503,
            missing_frame_status=503,
            invalid_threshold_status=422,
            invalid_image_status=400,
        )
        if meta.get("smoke_expected_ids"):
            report["sample_class_ids"] = check_sample(api, meta)
        if meta["family"] == "qaclip":
            prompts = {"prompts": ["一辆汽车", "一条公路"]}
            update = api.request("/api/prompts", json.dumps(prompts).encode(), "application/json")
            require(update["prompts"] == prompts["prompts"], "QA-CLIP prompts did not update")
            report["prompt_update"] = True
        report.update(offline_video(api, out, work, count, meta["family"]))
    final = api.request("/api/health")
    require(final["status"] == "ok" and final["inference_count"] > start, "No new inference")
    if mode == "offline":
        require(
            final["preview_enabled"] is False
            and final["preview_frames"] == 0
            and final["inference_count"] >= count + 1,
            "Unexpected offline processing state",
        )
    return report


def run_service(project, meta, variant, mode, out, work, count):
    import uvicorn
    import cv2

    cv2.setNumThreads(1)
    os.environ["WORKSPACE"] = str(work / "workspace")
    os.chdir(project)
    sys.path.insert(0, str(project))
    adapter = types.ModuleType("rknn3lite.api")
    adapter.RKNN3Lite = CPU
    sys.modules["rknn3lite"] = types.ModuleType("rknn3lite")
    sys.modules["rknn3lite.api"] = adapter
    script = project / "web_detection.py"
    args = ["--variant", variant, "--host", LOCAL, "--port", "0"]
    args.extend(
        {"offline": ["--camera_id", "-1"], "preview": ["--video", "video/test.mp4"], "stereo": []}[mode]
    )
    sys.argv = [str(script), *args]
    result, failures = {}, []

    def serve(app, host, port):
        require(host == LOCAL and port == 0, "Refusing non-loopback or fixed port")
        config = uvicorn.Config(
            app, host=host, port=port, access_log=True, headers=[("X-Host-Check", "ONNX-Runtime-CPU")]
        )
        server = uvicorn.Server(config)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind((LOCAL, 0))
            api = Loopback(sock.getsockname()[1])

            def test_client():
                try:
                    deadline = time.monotonic() + 120
                    while not server.started and time.monotonic() < deadline:
                        time.sleep(0.05)
                    require(server.started, "Startup timeout")
                    result.update(check(api, meta, variant, mode, out, work, count))
                except Exception:
                    failures.append(traceback.format_exc())
                finally:
                    server.should_exit = True

            client = threading.Thread(target=test_client, daemon=True)
            client.start()
            server.run(sockets=[sock])
            if server.started:
                client.join(timeout=5)
            require(not failures and result, "\n".join(failures) or "Web regression did not run")

    uvicorn.run = serve
    runpy.run_path(str(script), run_name="__main__")
    require(set(CPU.loaded) == set(meta.get("model_files", [variant])), "Wrong ONNX model selection")
    special = project / "special_engine.py"
    if special.is_file():
        result["special_engine_sha256"] = sha(special)
    if mode != "stereo":
        result["source_video_sha256"] = sha(project / "video/test.mp4")
    return dict(
        **SCOPE,
        family=meta["family"],
        variant=variant,
        mode=mode,
        status="passed",
        arguments=args,
        inputs=CPU.loaded,
        service_sha256=sha(script),
        engine_sha256=sha(project / "engine.py"),
        ui_sha256=sha(project / "index.html"),
        **result,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variants", nargs="*")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--worker", choices=["preview", "offline", "stereo"], help=argparse.SUPPRESS)
    parser.add_argument("--frames", type=int, default=5)
    args = parser.parse_args()
    require(1 <= args.frames <= 200, "Set --frames between 1 and 200")
    catalog = {}
    for path in sorted((ROOT / "src").glob("rk3572_*/project.json")):
        meta = read(path)
        for name in meta["variants"]:
            keys = meta.get("model_files", [name])
            ready = all(
                (ASSETS / (k + ".onnx")).is_file()
                and (path.parent / "conversion" / (k + ".json")).is_file()
                for k in keys
            )
            catalog[name] = (path.parent, meta, ready)
    items = list(catalog) if args.all else args.variants or ["yolo26n", "raftstereo-realtime-160x240"]
    OUT.mkdir(parents=True, exist_ok=True)
    if args.worker:
        (name,) = items
        project, meta, ready = catalog[name]
        out = OUT / name
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            work = Path(tmp)
            tempfile.tempdir = tmp
            rec = run_service(project, meta, name, args.worker, out, work, args.frames)
            save(out / (args.worker + ".json"), rec)
        return 0
    failed = []
    summary = OUT / "summary.json"
    results = read(summary)["results"] if summary.is_file() and not args.all else {}
    results = {name: result for name, result in results.items() if name in catalog}
    for name in dict.fromkeys(items):
        project, meta, ready = catalog[name]
        if not ready:
            results[name] = {"status": "missing host ONNX or conversion record"}
            print("SKIP", name, flush=True)
            if not args.all:
                failed.append((name, "inputs"))
            continue
        out = OUT / name
        out.mkdir(exist_ok=True)
        modes = ["stereo"] if meta["family"] == "raft-stereo" else ["preview", "offline"]
        results[name] = {}
        for mode in modes:
            print("HOST CPU", name, mode, flush=True)
            with (out / (mode + ".log")).open("w") as log:
                try:
                    cmd = [
                        sys.executable,
                        "-B",
                        "-u",
                        str(Path(__file__).resolve()),
                        "--worker",
                        mode,
                        "--frames",
                        str(args.frames),
                        name,
                    ]
                    env = dict(
                        os.environ,
                        HOME=str(out),
                        TMPDIR=str(out),
                        PYTHONDONTWRITEBYTECODE="1",
                        OMP_NUM_THREADS="2",
                        OPENBLAS_NUM_THREADS="1",
                        VECLIB_MAXIMUM_THREADS="2",
                        HF_HUB_OFFLINE="1",
                        TRANSFORMERS_OFFLINE="1",
                    )
                    proc = subprocess.run(
                        cmd, cwd=out, stdout=log, stderr=subprocess.STDOUT, env=env, timeout=420
                    )
                    require(proc.returncode == 0, f"Worker exited with code {proc.returncode}")
                    item = read(out / (mode + ".json"))
                except Exception as exc:
                    failed.append((name, mode))
                    item = dict(**SCOPE, variant=name, mode=mode, status="failed", error=str(exc))
                    save(out / (mode + ".json"), item)
                    print("FAILED", name, mode, flush=True)
            results[name][mode] = item["status"]
            save(summary, dict(**SCOPE, results=results))
    save(summary, dict(**SCOPE, results=results))
    print("Failed", failed, flush=True)
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
