"""Run a pinned RK3572 model from Hugging Face or a verified local export."""

import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.request import urlopen


def check(path, expected):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(
            f"Checksum mismatch for {path}. Replace the file with the pinned export."
        )


def resolve(root, spec, offline=False):
    folder = root
    for name, digest in spec["files"].items():
        path = folder / name
        if not path.exists():
            if offline or "repo" not in spec:
                raise FileNotFoundError(
                    f"Missing {path}. Mount the matching export under /app/model."
                )
            folder.mkdir(parents=True, exist_ok=True)
            relative = f"RK3572/{spec['variant']}/{name}"
            url = f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/{relative}"
            print(f"Fetching {relative}", file=sys.stderr)
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                part = Path(tmp) / name
                with urlopen(url, timeout=60) as response, part.open("xb") as out:
                    shutil.copyfileobj(response, out)
                check(part, digest)
                os.replace(part, path)
        else:
            check(path, digest)
    return folder


@contextmanager
def session(folder, name):
    import numpy as np
    from rknn3lite.api import RKNN3Lite

    net = RKNN3Lite()
    try:
        if net.load_rknn(str(folder / f"{name}.rknn"), str(folder / f"{name}.weight")):
            raise RuntimeError(f"Cannot load {name}")
        if net.init_runtime(target="rk3572", core_mask=1):
            raise RuntimeError("RK3572 initialization failed")

        def infer(x):
            layout = "nhwc"
            start = time.perf_counter()
            values = net.inference(
                inputs=[np.ascontiguousarray(x)], data_format=[layout]
            )
            infer.elapsed += (time.perf_counter() - start) * 1000
            count = 12
            if (
                values is None
                or len(values) != count
                or not all(np.isfinite(y).all() for y in values)
            ):
                raise RuntimeError(f"Invalid {name} outputs")
            return values

        infer.elapsed = 0
        yield infer
    finally:
        net.release()


def prepare():
    root = Path(__file__).resolve().parent
    spec = json.loads((root / "project.json").read_text())["assets"]
    folder = resolve(root / "model", spec)
    return folder
