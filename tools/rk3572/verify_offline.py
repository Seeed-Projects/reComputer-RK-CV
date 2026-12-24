"""Validate the live RK3572 app in upload-only mode with the camera disabled.

Run from the project tree root with the board's Python 3.11 environment.
No Web backend is replaced. The HTTP client also used for host regressions
uploads a five-frame clip, starts analysis and verifies the resulting MP4.
"""
import argparse
from contextlib import chdir
import json
import os
from pathlib import Path
import socket
import tempfile
import time

from host_web_check import Loopback, check, read, require, save, sha
from validate_board import child, check_health, native_command


def verify(project, meta, name, output):
    require(meta["target_platform"] == "rk3572", "Wrong target")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    api = Loopback(port)
    args = native_command(project, "web_detection.py", name)
    args += ["--camera_id", "-1", "--host", "127.0.0.1", "--port", str(port)]
    with tempfile.TemporaryDirectory() as td, chdir(project):
        work = Path(td)
        env = dict(os.environ, WORKSPACE=str(work / "workspace"), PYTHONDONTWRITEBYTECODE="1")
        log = output / (name + "-offline.log")
        with child(project, args, log, env) as process:
            deadline = time.monotonic() + 180
            while True:
                require(process.poll() is None, "Service exited early, see " + str(log))
                require(time.monotonic() < deadline, "Server startup timed out")
                try:
                    first = api.request("/api/health")
                    break
                except OSError:
                    time.sleep(0.25)
            check_health(first, name)
            # check() only sends HTTP requests. No simulator or CPU adapter is used.
            result = check(api, meta, name, "offline", work, work, 5)
            last = api.request("/api/health")
            check_health(last, name)
        result.update(status="passed", camera_id=-1, variant=name, family=meta["family"],
                      execution="RK3572 native Web upload", first_health=first,
                      final_health=last, source_sha256=sha(project / "video/test.mp4"))
        save(output / (name + "-offline.json"), result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, default=Path("tools/rk3572/.work/offline"))
    parser.add_argument("--variants", nargs="+")
    args = parser.parse_args()
    dest = args.out.resolve()
    dest.mkdir(exist_ok=True, parents=True)
    available = {}
    for path in sorted(args.root.resolve().glob("src/rk3572_*/project.json")):
        meta = read(path)
        if meta["family"] != "raft-stereo":
            for variant in meta["variants"]:
                available[variant] = (path.parent, meta)
    selected = args.variants or list(available)
    require(selected and not set(selected).difference(available), "Unknown or unsupported variant")
    errors = {}
    for variant in selected:
        try:
            verify(*available[variant], variant, dest)
            print("PASS", variant, flush=True)
        except Exception as exc:
            errors[variant] = str(exc)
            print("FAIL", variant, exc, flush=True)
    if errors:
        raise SystemExit(json.dumps(errors))
