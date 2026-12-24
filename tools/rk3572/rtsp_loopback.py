"""RTSP-over-TCP smoke test for RK3572 CV. All traffic stays on 127.0.0.1."""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.request

import cv2
import numpy as np

HOST = "127.0.0.1"
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def require(ok, desc):
    if not ok:
        raise RuntimeError(desc)


def raw_packets(path):
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_FORMAT, -1])
    require(cap.isOpened(), "OpenCV FFmpeg raw H.264 demux failed")
    packets = []
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        require(fps > 0, "Missing frame rate")
        while True:
            ok, buf = cap.read()
            if not ok:
                break
            pts = round(cap.get(cv2.CAP_PROP_PTS))
            nalus = [n for n in re.split(b'\x00\x00\x00?\x01', buf.tobytes()) if n]
            packets.append((pts, nalus))
    finally:
        cap.release()
    require(len(packets) > 15, "Need at least 16 frames")
    params = {n[0] & 31: n for n in packets[0][1]}
    require({7, 8, 5} <= params.keys(), "Expected Annex B SPS/PPS and IDR in H.264 frame zero")
    return fps, packets, params


def fragments(nalu):
    if len(nalu) <= 1398:
        yield nalu
        return
    for pos in range(1, len(nalu), 1396):
        fu_header = (nalu[0] & 31) | (128 if pos == 1 else 0) | (64 if pos + 1396 >= len(nalu) else 0)
        yield bytes([(nalu[0] & 224) | 28, fu_header]) + nalu[pos:pos+1396]


def serve(listener, media, stats, timeout):
    fps, packets, params = media
    profile = params[7][1:4].hex()
    sets = ",".join(base64.b64encode(params[k]).decode() for k in [7, 8])
    sdp = ("v=0\r\no=- 10 10 IN IP4 127.0.0.1\r\ns=Traffic\r\nc=IN IP4 127.0.0.1\r\n"
           "t=0 0\r\na=control:*\r\nm=video 0 RTP/AVP 96\r\na=rtpmap:96 H264/90000\r\n"
           f"a=fmtp:96 packetization-mode=1;profile-level-id={profile};sprop-parameter-sets={sets}\r\n"
           f"a=framerate:{fps:g}\r\na=control:trackID=0\r\n")
    url = stats["rtsp"]
    try:
        listener.settimeout(timeout)
        conn, _ = listener.accept()
        with conn, conn.makefile("rb") as reader:
            conn.settimeout(15)
            while True:
                line = reader.readline(8192)
                if not line:
                    return
                method = line.decode().split()[0]
                headers = {}
                while True:
                    line = reader.readline(8192).decode().strip()
                    if not line:
                        break
                    k, v = line.split(":", 1)
                    headers[k.lower()] = v.strip()
                stats["methods"].append(method)
                hdrs = {"CSeq": headers["cseq"]}
                body = ""
                if method == "OPTIONS":
                    hdrs["Public"] = "OPTIONS, DESCRIBE, SETUP, PLAY, TEARDOWN"
                elif method == "DESCRIBE":
                    hdrs.update({"Content-Base": url+"/", "Content-Type": "application/sdp"})
                    body = sdp
                elif method == "SETUP":
                    require("RTP/AVP/TCP" in headers["transport"], "Use RTSP over TCP")
                    hdrs.update({"Session":"7248;timeout=180", "Transport":"RTP/AVP/TCP;unicast;interleaved=0-1"})
                elif method == "PLAY":
                    hdrs.update({"Session":"7248", "RTP-Info":f"url={url}/trackID=0;seq=1;rtptime=90000"})
                else:
                    return
                hdrs["Content-Length"] = str(len(body))
                conn.sendall(("RTSP/1.0 200 OK\r\n" + "".join(f"{k}: {v}\r\n" for k,v in hdrs.items()) + "\r\n" + body).encode())
                if method == "PLAY":
                    break
            start = time.monotonic()
            seq = 1
            i = 0
            while time.monotonic() - start < timeout:
                time.sleep(max(0, start + i/fps - time.monotonic()))
                turn, idx = divmod(i, len(packets))
                pts, nalus = packets[idx]
                ts = 90000 + round((pts + turn*len(packets)) * 90000 / fps)
                pieces = [x for n in nalus for x in fragments(n)]
                wire = bytearray()
                for j, piece in enumerate(pieces):
                    mark = 128 if j == len(pieces)-1 else 0
                    wire.extend(struct.pack("!BBHBBHII", 36, 0, len(piece)+12, 128, 96 | mark, seq, ts, 7248))
                    wire.extend(piece)
                    seq = (seq+1) % 65536
                conn.sendall(wire)
                i += 1
                stats["frames_sent"] = i
    except (BrokenPipeError, ConnectionResetError):
        pass
    except Exception as exc:
        stats["error"] = str(exc)


def check_decoder(url, n):
    cap = cv2.VideoCapture(url)
    try:
        require(cap.isOpened(), "RTSP open failed")
        digests = set()
        for _ in range(n):
            ok, frame = cap.read()
            require(ok and frame.shape[:2] == (1080, 1920), "Invalid RTSP frame")
            digests.add(hashlib.sha256(frame).hexdigest())
        require(len(digests)>1, "No movement")
        return dict(decoded=n, distinct_frames=len(digests), mode="decoder only")
    finally:
        cap.release()


def check_web(args, project, url):
    runtime = args.root.resolve() / "runtime/rk3572/runtime.py"
    with socket.socket() as s:
        s.bind((HOST, 0))
        port = s.getsockname()[1]
    def get(path):
        with HTTP.open(f"http://{HOST}:{port}/api/{path}",timeout=5) as response:
            return response.read()
    cmd = [sys.executable, str(runtime), "python3", "web_detection.py", "--variant", args.variant,
           "--rtsp", url, "--host", HOST, "--port", str(port)]
    log = args.out / (args.variant+"-rtsp.log")
    with log.open("w") as stream:
        proc = subprocess.Popen(cmd, cwd=project, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            start = time.monotonic()
            first = None
            while time.monotonic()-start < args.timeout:
                require(proc.poll() is None, f"Web start failed, see {log}")
                time.sleep(.25)
                try:
                    h = json.loads(get("health"))
                except OSError:
                    continue
                require(h["status"]=="ok" and h["model"]==args.variant and h["accelerator"]=="rk3572" and h["preview_enabled"] and not h["preview_error"], str(h))
                if not h["preview_frames"]:
                    continue
                if first is None:
                    first = h
                    initial = get("snapshot")
                if h["preview_frames"] - first["preview_frames"] < args.frames or h["inference_count"] <= first["inference_count"]:
                    continue
                image = get("snapshot")
                require(image != initial and cv2.imdecode(np.frombuffer(image,np.uint8),1) is not None, "Snapshot test failed")
                (args.out / (args.variant+"-rtsp.jpg")).write_bytes(image)
                return dict(mode="native web RTSP loopback", first_health=first, final_health=h,
                            snapshot_sha256=hashlib.sha256(image).hexdigest(), snapshot_changed=True)
            raise TimeoutError(f"Web validation timeout, see {log}")
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--variant", default="yolo26n")
    p.add_argument("--out", type=Path, default=Path("rtsp-results"))
    p.add_argument("--frames", type=int, default=12)
    p.add_argument("--timeout", type=int, default=120)
    p.add_argument("--self-test", action="store_true")
    a = p.parse_args()
    require(a.frames>=2 and a.timeout>0, "Need positive timeout and at least 2 frames")
    project = next(j.parent for j in a.root.glob("src/rk3572_*/project.json") if a.variant in json.loads(j.read_text())["variants"])
    path = project / "video/test.mp4"
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
    media = raw_packets(path)
    a.out.mkdir(parents=True, exist_ok=True)
    with socket.socket() as listener:
        listener.bind((HOST,0))
        listener.listen(1)
        url = f"rtsp://{HOST}:{listener.getsockname()[1]}/traffic"
        stats = dict(rtsp=url, transport="TCP interleaved", methods=[], frames_sent=0,
                     source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), variant=a.variant)
        thread = threading.Thread(target=serve, args=(listener,media,stats,a.timeout),daemon=True)
        thread.start()
        result = check_decoder(url,a.frames) if a.self_test else check_web(a,project,url)
        require("PLAY" in stats["methods"] and "error" not in stats, str(stats))
        result.update(stats,status="passed")
        content=json.dumps(result,indent=2)+"\n"
        suffix="-decoder.json" if a.self_test else "-rtsp.json"
        (a.out/(a.variant+suffix)).write_text(content)
        print(content,flush=True)
