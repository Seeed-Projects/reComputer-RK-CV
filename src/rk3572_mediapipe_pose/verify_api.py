"""Submit a local example to the running Docker service."""

import argparse
import json
import urllib.request
import uuid
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("file", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    with urllib.request.urlopen(args.url + "/api/health", timeout=5) as r:
        if json.load(r)["status"] != "ok":
            raise RuntimeError("Service unhealthy")
    boundary = uuid.uuid4().hex
    body = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="input"\r\n\r\n'.encode()
        + args.file.read_bytes()
        + f"\r\n--{boundary}--\r\n".encode()
    )
    req = urllib.request.Request(
        args.url + "/api/models/mediapipe-pose/predict",
        body,
        {"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        data = json.load(r)["predictions"]
    print(json.dumps(data, ensure_ascii=False)[:1024])


if __name__ == "__main__":
    main()
