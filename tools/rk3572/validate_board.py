#!/usr/bin/env python3
"""Run RK3572 benchmarks and HTTP regressions serially, without a Docker build.

Run with the same Python environment as web_detection.py:
    python validate_board.py --root . --variants yolo26n yolo26s
    python validate_board.py --root . --families raft-stereo
Omit the selectors to test every RK3572 project present in src/.
"""

import argparse
import fcntl
import hashlib
import json
import math
import os
import platform
import signal
import socket
import subprocess
import sys
import tempfile
import time
import traceback
import urllib.error
import urllib.request
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

LOCAL = "127.0.0.1"
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def now():
    return datetime.now(timezone.utc).isoformat()


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def save(path, data):
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


@contextmanager
def child(cwd, command, logfile, env):
    with logfile.open("w") as log:
        proc = subprocess.Popen(
            [sys.executable, "-u", *command],
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            yield proc
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait(timeout=10)


def run(cwd, command, logfile, env, timeout):
    with child(cwd, command, logfile, env) as proc:
        rc = proc.wait(timeout=timeout)
        require(rc == 0, f"{command[0]} exited {rc}, see {logfile.name}")


def native_command(project, script, variant):
    runtime = project.parent.parent / "runtime/rk3572/runtime.py"
    require(runtime.is_file(), f"Missing native launcher: {runtime}")
    # child() invokes the launcher with sys.executable. The launcher dispatches
    # "python3 script.py" via runpy so its configured Lite module stays active.
    return [str(runtime), "python3", script, "--variant", variant]


def benchmark(project, meta, variant, out, tmp, env, hashes, args):
    report = tmp / f"benchmark-{variant}.json"
    command = native_command(project, "benchmark.py", variant)
    command.extend(["--warmup", str(args.warmup), "--frames", str(args.frames), "--output", str(report)])
    run(project, command, out / f"benchmark-{variant}.log", env, args.timeout)
    data = json.loads(report.read_text())
    require(
        data["variant"] == variant and data["warmup"] == args.warmup and data["frames"] == args.frames,
        "Benchmark variant or sample count mismatch",
    )
    require(
        data["quantization"].lower() == "w8a8" and int(str(data["core_mask"]), 0) == 1,
        "Expected W8A8, core 0x1",
    )
    for key in ("runtime", "pipeline"):
        samples, fps = data[key + "_samples_ms"], data[key + "_fps"]
        require(
            len(samples) == args.frames
            and all(math.isfinite(x) and x > 0 for x in samples)
            and math.isclose(fps, 1000 * args.frames / sum(samples), rel_tol=0.0001),
            f"Invalid {key} timing evidence",
        )
    require(data.get("artifact_hashes", hashes) == hashes, "Benchmark model hash mismatch")
    data["artifact_hashes"] = hashes
    data["target_platform"] = "rk3572"
    data.setdefault("measured_at_utc", now())
    data.setdefault("host_arch", platform.machine())
    data.setdefault("runtime", "RKNN3 Lite " + meta["runtime_version"])
    expected = set(meta.get("smoke_expected_ids", []))
    if expected:
        require(expected.issubset(data["smoke"]["actual_class_ids"]), "Sample class mismatch")
        require(report.with_suffix(".smoke.jpg").stat().st_size > 0, "Missing smoke preview")
    family = meta["family"]
    if family == "raft-stereo":
        pred = data["last_predictions"][0]
        require(
            pred["kind"] == "disparity"
            and 0 < pred["valid_fraction"] <= 1
            and pred["maximum"] > pred["minimum"],
            "Invalid or constant disparity output",
        )
        require(data["paired_inputs"] == 2 and data["iterations"] == 1, "Invalid stereo settings")
    if family == "qaclip":
        require(
            len(data["last_predictions"]) == len(meta["prompts"]) and data["text_setup_ms"] > 0,
            "Missing text or vision output",
        )
    require(report.with_suffix(".jpg").stat().st_size > 0, "Missing benchmark preview")
    save(report, data)
    for path in tmp.glob(f"benchmark-{variant}.*"):
        path.replace(out / path.name)
    return {k: data[k] for k in ("runtime_fps", "pipeline_fps", "runtime_p95_ms", "warmup", "frames")}


def get(url, timeout=5):
    with HTTP.open(url, timeout=timeout) as response:
        return response.read()


def check_health(h, variant):
    require(
        h["status"] == "ok"
        and h["model"] == variant
        and h["quantization"].lower() == "w8a8"
        and h["accelerator"].lower() == "rk3572"
        and not h.get("preview_error"),
        f"Unexpected health response: {h}",
    )


def wait_ready(server, url, variant, stereo, timeout):
    deadline = time.monotonic() + timeout
    last_error = "service did not become ready"
    while time.monotonic() < deadline:
        require(server.poll() is None, f"Web server exited {server.returncode} before readiness")
        try:
            h = json.loads(get(url + "/api/health", timeout=3))
            check_health(h, variant)
            if stereo or (h["preview_frames"] > 0 and h["inference_count"] > 0):
                return h
            last_error = "waiting for first preview frame"
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            last_error = str(exc)
        time.sleep(0.4)
    raise TimeoutError(f"Web startup timeout: {last_error}")


def web(project, meta, variant, out, tmp, env, args):
    # Bind loopback only, and refuse to reuse a port already owned by another service.
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind((LOCAL, args.port))
        port = probe.getsockname()[1]
    url = f"http://{LOCAL}:{port}"
    stereo = meta["family"] == "raft-stereo"
    command = native_command(project, "web_detection.py", variant)
    command.extend(["--host", LOCAL, "--port", str(port)])
    if not stereo:
        command.extend(["--video", "video/test.mp4"])
    with child(project, command, out / f"web-{variant}.log", env) as server:
        before = wait_ready(server, url, variant, stereo, args.startup_timeout)
        require(b"<html" in get(url + "/").lower(), "Missing HTML interface")
        preview = get(url + ("/api/sample" if stereo else "/api/snapshot"), timeout=120)
        require(preview.startswith(b"\xff\xd8") and preview.endswith(b"\xff\xd9"), "Invalid JPEG")
        api_log = out / f"api-{variant}.log"
        if stereo:
            # The shipped verifier fixes localhost:8000 and validation/api.json.
            # Isolate its output and point only this temporary copy at the test port.
            verifier = (project / "verify_stereo.py").read_text()
            require("http://127.0.0.1:8000" in verifier, "Unexpected stereo verifier URL")
            (tmp / "verify_stereo.py").write_text(verifier.replace("http://127.0.0.1:8000", url))
            (tmp / "model").symlink_to(project / "model", target_is_directory=True)
            (tmp / "validation").mkdir()
            report = tmp / "validation/api.json"
            run(tmp, ["verify_stereo.py"], api_log, env, args.timeout)
            fields = dict(paired_upload=True, sample_jpeg=True, missing_input_status=422)
        else:
            report = tmp / "api.json"
            run(
                project,
                ["verify_api.py", "--url", url, "--output", str(report)],
                api_log,
                env,
                args.timeout,
            )
            fields = dict(
                snapshot=True,
                concurrent_identical_predictions=8,
                mjpeg=True,
                invalid_threshold_status=422,
                invalid_media_status=400,
                offline_video_frames=3,
            )
        data = json.loads(report.read_text())
        check_health(data["health"], variant)
        for key, expected in fields.items():
            require(data.get(key) == expected, f"Missing or invalid API evidence: {key}")
        if meta["family"] == "qaclip":
            require(len(data["prompt_update"]["prompts"]) == 2, "Prompt update failed")
        after = json.loads(get(url + "/api/health"))
        check_health(after, variant)
        require(
            server.poll() is None and after["inference_count"] > before["inference_count"],
            "No new inferences during API checks",
        )
        data["final_health"] = after
        (out / f"preview-{variant}.jpg").write_bytes(preview)
        save(out / f"api-{variant}.json", data)
        return fields


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    select = parser.add_mutually_exclusive_group()
    select.add_argument("--variants", "--variant", nargs="+", action="extend")
    select.add_argument("--families", "--family", nargs="+", action="extend")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--benchmark-only", action="store_true")
    mode.add_argument("--api-only", action="store_true")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--frames", type=int, default=30)
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--startup-timeout", type=int, default=180)
    parser.add_argument("--port", type=int, default=0, help="0 chooses a free local port per variant")
    args = parser.parse_args()
    if args.frames <= 0 or args.warmup < 0 or min(args.timeout, args.startup_timeout) < 1:
        parser.error("Frames and timeouts must be positive, warmup cannot be negative")
    root = args.root.resolve()
    available = {}
    for p in sorted((root / "src").glob("rk3572_*/project.json")):
        m = json.loads(p.read_text())
        for name in m["variants"]:
            require(
                name not in available and Path(name).name == name,
                f"Invalid or duplicate variant: {name}",
            )
            available[name] = (p.parent, m)
    selected = args.variants or [
        v for v, (_, m) in available.items() if not args.families or m["family"] in args.families
    ]
    unknown = (set(args.families or []) - {m["family"] for _, m in available.values()}) | (
        set(selected) - set(available)
    )
    if unknown or not selected:
        parser.error(
            f"No matching RK3572 project or unknown selection: {sorted(unknown)} under {root}/src"
        )
    for name in selected:
        project, meta = available[name]
        if meta["family"] == "qaclip" and not (project / "model/qaclip-vision.weight").is_file():
            parser.error(f"Restore the QA-CLIP vision weight first. Run python3 {project / 'scripts/prepare_assets.py'}")
    workdir = root / "tools/rk3572/.work"
    workdir.mkdir(parents=True, exist_ok=True)
    lock = (workdir / ".validate-rk3572.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error("A board validation run is already active in this directory")
    env = dict(
        os.environ,
        PYTHONOPTIMIZE="0",
        PYTHONUNBUFFERED="1",
        NO_PROXY="127.0.0.1,localhost",
        no_proxy="127.0.0.1,localhost",
    )
    status_file = workdir / "validation-status.json"
    summary = json.loads(status_file.read_text()) if status_file.is_file() else {}
    failed = []
    for variant in dict.fromkeys(selected):
        project, meta = available[variant]
        out = project / "validation"
        out.mkdir(exist_ok=True)
        record = dict(
            family=meta["family"],
            variant=variant,
            started_at_utc=now(),
            status="running",
            platform="rk3572",
            kernel=platform.release(),
            python=platform.python_version(),
            mode="benchmark" if args.benchmark_only else "api" if args.api_only else "full",
        )
        summary[variant] = record
        save(status_file, summary)
        print("START", variant, record["mode"], flush=True)
        try:
            with tempfile.TemporaryDirectory(dir=out, prefix=".check-") as work:
                tmp = Path(work)
                env["WORKSPACE"] = str(tmp / "workspace")
                hashes = {
                    name: {ext: digest(project / "model" / (name + ext)) for ext in (".rknn", ".weight")}
                    for name in meta.get("model_files", [variant])
                }
                record["artifact_hashes"] = hashes
                if not args.api_only:
                    record["benchmark"] = benchmark(project, meta, variant, out, tmp, env, hashes, args)
                    print("BENCHMARK", variant, record["benchmark"], flush=True)
                    save(status_file, summary)
                if not args.benchmark_only:
                    record["api"] = web(project, meta, variant, out, tmp, env, args)
                record["status"] = "passed"
        except Exception as exc:
            failed.append(variant)
            record.update(status="failed", error=str(exc))
            (out / f"error-{variant}.log").write_text(traceback.format_exc())
        finally:
            if record["status"] == "running":
                record["status"] = "interrupted"
            record["finished_at_utc"] = now()
            save(out / f"status-{variant}.json", record)
            save(status_file, summary)
            print(record["status"].upper(), variant, record.get("error", ""), flush=True)
    if failed:
        print("FAILED VARIANTS", ", ".join(failed), file=sys.stderr)
        return 1
    return 0


def interrupt(*_):
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, interrupt)
    sys.exit(main())
