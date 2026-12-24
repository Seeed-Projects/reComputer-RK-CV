"""Make model manifests from checked conversion results, without any Git or Docker operations."""

import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def write_if_changed(path, data):
    if path.is_file() and digest(path) == hashlib.sha256(data).hexdigest():
        return
    tmp = path.with_name("." + path.name + ".new")
    tmp.write_bytes(data)
    tmp.replace(path)


def split_vision(weight):
    parts = []
    with weight.open("rb") as f:
        for i, data in enumerate(iter(lambda: f.read(80 * 1024**2), b"")):
            name = weight.name + f".part-{i:03d}"
            write_if_changed(weight.parent / name, data)
            parts.append(dict(filename=name, size=len(data), sha256=hashlib.sha256(data).hexdigest()))
    spec = dict(filename=weight.name, sha256=digest(weight), size=weight.stat().st_size, parts=parts)
    write_if_changed(weight.with_suffix(".parts.json"), (json.dumps(spec, indent=2) + "\n").encode())


def generate(d):
    meta = json.loads((d / "project.json").read_text())
    for name in meta.get("model_files", meta["variants"]):
        info = json.loads((d / "conversion" / (name + ".json")).read_text())
        files = [d / "model" / (name + suffix) for suffix in (".rknn", ".weight")]
        if not (
            info["config"]["target_platform"] == "rk3572"
            and info["config"]["quantized_dtype"] == "w8a8"
            and info["do_quantization"]
            and info["hashes"] == list(map(digest, files))
        ):
            raise ValueError("Invalid build receipt for " + name)
    if meta["family"] == "qaclip":
        split_vision(d / "model/qaclip-vision.weight")
    paths = [
        p
        for p in (d / "model").rglob("*")
        if p.is_file()
        and ".part-" not in p.name
        and not p.name.startswith(".")
        and p.suffix not in (".onnx", ".pt")
    ]
    if meta["family"] != "raft-stereo":
        paths.append(d / "video/test.mp4")
    content = "".join(f"{digest(p)}  {p.relative_to(d).as_posix()}\n" for p in sorted(paths))
    write_if_changed(d / "SHA256SUMS", content.encode())
    print(meta["family"], len(paths), "files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--family", nargs="+")
    args = parser.parse_args()
    projects = {
        json.loads(p.read_text())["family"]: p.parent
        for p in args.root.glob("src/rk3572_*/project.json")
    }
    if not projects:
        parser.error("No RK3572 projects")
    for key in args.family or sorted(projects):
        generate(projects[key])
