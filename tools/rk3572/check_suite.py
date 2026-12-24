#!/usr/bin/env python3
"""Read-only RK3572 preflight for Python 3.8+. No model imports, Docker, or network.

Run with --root /path/to/reComputer-RK-CV. The default requires all release
assets and per-variant native test results. --source-only skips converted
assets and board evidence. --skip-board still requires the complete assets.
If .git is present, Git checks ignored or LFS-filtered release inputs. Use
--require-tracked after staging to catch untracked files as well.
"""

import argparse
import ast
import fnmatch
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

SDK = "1.1.0"
TRAFFIC_VIDEO = "4b4f60ba4dcafcba893d8d5980941462bac8562cdb60a3075ad9c45fe9a2bb68"
POSE_VIDEO = "68bcfd7f986e9412dfafcc6d20c998c0441a74d5d3384bc276e71ec2558f2536"
VARIANTS = {
    "mobilenetv2": ["mobilenetv2-12"],
    "resnet": ["resnet50-v2-7"],
    **{f: [f + s for s in "nsm"] for f in ("yolov5", "yolov6", "yolov8", "yolo26")},
    "yolo26-segment": ["yolo26" + s + "-seg" for s in "nsm"],
    "yolo26-pose": ["yolo26" + s + "-pose" for s in "nsm"],
    "qaclip": ["qaclip-vit-l14"],
    "raft-stereo": [
        "raftstereo-" + n + "-160x240" for n in ("eth3d", "middlebury", "sceneflow", "realtime")
    ],
}
PARTITIONS = {
    "qaclip": ["qaclip-text", "qaclip-vision"],
}
WEIGHT = "model/qaclip-vision.weight"
SDK_HASHES = {
    "lib/librknn3_api.so": "c6d84cf2104658f11d4d0540250c930e13887cce76d2ccf5d6ffed2ef7efed72",
    "lib/librknn3_api_native.so": "0193c4276eec301c438470c23eaf7692b944fc7a20d2e0a9754a06a010e958d0",
    "rknn3-toolkit-lite-packages/rknn3_toolkit_lite-1.1.0-cp311-cp311-manylinux_2_17_aarch64.manylinux2014_aarch64.whl": "421b5e0ad1057d79431ec19068a89aa2bab53ee4ca9a8047efbb851f248b7209",
}
SHA = re.compile(r"[0-9a-f]{64}")
OLD = re.compile(r"rk3588|r[vk]182[08x]|rknn3_transfer|/run/lock|/lib/modules", re.I)


def video_sha256(family):
    if family not in VARIANTS or family == "raft-stereo":
        raise ValueError("No bundled video for " + family)
    return POSE_VIDEO if family == "yolo26-pose" else TRAFFIC_VIDEO


def require(ok, message):
    if not ok:
        raise ValueError(message)


def fields(obj, **expected):
    for key, value in expected.items():
        require(key in obj and obj[key] == value, "missing or incorrect " + key)


def relative(name):
    p = Path(name)
    require(
        name and not p.is_absolute() and ".." not in p.parts and "\\" not in name,
        "invalid relative path " + repr(name),
    )
    return p.as_posix()


def ignored(name, rules):
    # Match the simple path, directory and wildcard rules in this suite.
    excluded = False
    for line in rules:
        pattern = line.strip().lstrip("!").strip("/")
        if not pattern or pattern.startswith("#"):
            continue
        if fnmatch.fnmatchcase(name, pattern) or name.startswith(pattern + "/"):
            excluded = not line.startswith("!")
    return excluded


def digest(path, combined=None):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
            if combined is not None:
                combined.update(block)
    return h.hexdigest()


class Audit:
    def __init__(self, args):
        self.args = args
        self.root = args.root.resolve()
        self.required = set()
        self.errors = []
        self.hashes = {}

    def run(self, label, func, *args):
        try:
            func(*args)
        except (
            OSError,
            ValueError,
            KeyError,
            IndexError,
            TypeError,
            AttributeError,
            RuntimeError,
            SyntaxError,
            ArithmeticError,
            subprocess.SubprocessError,
        ) as exc:
            self.errors.append("{}: {}".format(label, exc))

    def file(self, path, generated=False):
        rel = path.relative_to(self.root).as_posix()
        require(path.is_file() and path.stat().st_size, "missing or empty " + rel)
        require(path.resolve() == path, "symlink in release inputs " + rel)
        if not generated:
            require(path.stat().st_size <= 100 * 1024**2, "Git file exceeds 100 MiB " + rel)
            self.required.add(rel)
        with path.open("rb") as src:
            head = src.read(140)
        require(
            not head.startswith(b"version https://git-lfs.github.com/spec/"),
            "unresolved LFS pointer " + rel,
        )
        if path.suffix in (".jpg", ".jpeg"):
            require(head.startswith(b"\xff\xd8"), "invalid JPEG " + rel)
        if path.suffix == ".png":
            require(head.startswith(b"\x89PNG"), "invalid PNG " + rel)
        if path.suffix == ".npy":
            require(head.startswith(b"\x93NUMPY"), "invalid NPY " + rel)
        if path.suffix in (".rknn", ".weight"):
            magic = b"RKNX-W" if path.suffix == ".weight" else b"RKNX\x00"
            require(len(head) >= 64 and head.startswith(magic), "invalid RKNN3 artifact " + rel)
        return path

    def text(self, path):
        return self.file(path).read_text(encoding="utf-8")

    def read(self, path):
        return json.loads(self.text(path))

    def hash(self, path):
        if path not in self.hashes:
            self.hashes[path] = digest(self.file(path))
        return self.hashes[path]

    def manifest(self, directory, filename, required, generated=()):
        seen = {}
        rules = self.text(directory / ".dockerignore").splitlines()
        for number, line in enumerate(self.text(directory / filename).splitlines(), 1):
            m = re.fullmatch(r"([0-9a-f]{64}) [ *](.+)", line)
            require(m, "{}:{} invalid checksum entry".format(filename, number))
            expected, name = m.group(1), relative(m.group(2))
            require(name not in seen, "duplicate checksum " + name)
            require(
                name in generated or not ignored(name, rules), "excluded from Docker context " + name
            )
            require(not name.startswith(WEIGHT + ".part-"), "assembly deletes chunks before sha256sum")
            seen[name] = self.hash(directory / name)
            require(expected == seen[name], "SHA256 mismatch " + name)
        missing = set(required) - set(seen)
        require(not missing, "missing from {}: {}".format(filename, ", ".join(sorted(missing))))
        return seen

    def runtime(self):
        d = self.root / "runtime/rk3572"
        manifest = self.manifest(d, "ASSET_SHA256SUMS", SDK_HASHES)
        for name, expected in SDK_HASHES.items():
            require(manifest[name] == expected, "unexpected SDK binary " + name)
        require(
            {p.relative_to(d).as_posix() for p in d.rglob("*.whl")}
            == {k for k in SDK_HASHES if k.endswith(".whl")},
            "unexpected Lite wheel",
        )
        for name in ["LICENSE.rknn3-runtime", "requirements.txt", "README.md", "test_runtime.py"]:
            self.file(d / name)
        rules = self.text(d / ".dockerignore").splitlines()
        for name in ("runtime.py", "ASSET_SHA256SUMS", "requirements.txt", "LICENSE.rknn3-runtime"):
            require(not ignored(name, rules), "runtime Docker input excluded " + name)
        launcher = self.text(d / "runtime.py")
        ast.parse(launcher)
        docker = self.text(self.root / "docker/rk3572/runtime.dockerfile")
        for token in (
            "LIBRKNN3RT_PATHS[:]",
            "librknn3_api_native.so",
            "/dev/rknpu3",
            "rknn3_find_devices",
            "runpy.run_path",
            "doctor",
            SDK,
        ):
            require(token in launcher, "launcher missing " + token)
        for token in (
            "python:3.11",
            "sha256sum -c ASSET_SHA256SUMS",
            "requirements.txt",
            "rknn3-toolkit-lite-packages/*.whl",
            'ENTRYPOINT ["python3", "/opt/rk3572-runtime/runtime.py"]',
        ):
            require(token in docker, "runtime Dockerfile missing " + token)
        require(not OLD.search(launcher + docker), "legacy launcher dependency")

    def chunks(self, d):
        spec = self.read(d / "model/qaclip-vision.parts.json")
        fields(spec, filename=Path(WEIGHT).name)
        full, size, parts = hashlib.sha256(), 0, set()
        rules = self.text(d / ".dockerignore").splitlines()
        require(ignored(WEIGHT, rules), "exclude the assembled weight from Docker input")
        for entry in spec["parts"]:
            name = "model/" + relative(entry["filename"])
            require(
                name.startswith(WEIGHT + ".part-") and name not in parts and not ignored(name, rules),
                "invalid, duplicate, or Docker-excluded chunk " + name,
            )
            parts.add(name)
            path = self.file(d / name)
            if len(parts) == 1:
                with path.open("rb") as first:
                    require(first.read(6) == b"RKNX-W", "invalid QA-CLIP vision weight")
            fields(entry, sha256=digest(path, full), size=path.stat().st_size)
            size += entry["size"]
        require(
            parts and parts == {p.relative_to(d).as_posix() for p in d.glob(WEIGHT + ".part-*")},
            "chunk list differs from files in model/",
        )
        fields(spec, sha256=full.hexdigest(), size=size)
        target = d / WEIGHT
        if target.exists():
            require(
                digest(self.file(target, generated=True)) == full.hexdigest(), "stale assembled weight"
            )
        self.hashes[target] = full.hexdigest()  # A fresh checkout need not have the generated file.

    def sources(self, d, family, meta):
        stereo = family == "raft-stereo"
        special = family in PARTITIONS or stereo
        variants = VARIANTS[family]
        fields(
            meta,
            family=family,
            variants=variants,
            target_platform="rk3572",
            core_mask=1,
            runtime_version=SDK,
            runtime_base="rk3572-runtime:" + SDK,
            quantization="w8a8",
            image="rk3572-" + family,
        )
        require(meta["default_variant"] in variants, "unknown default_variant")
        require(meta.get("model_files") == PARTITIONS.get(family), "wrong partition names or order")
        if not special:
            require(meta["smoke_expected_ids"], "sample test has no expected classes")
        if stereo:
            fields(meta, paired_inputs=2, iterations=1)
        if family == "qaclip":
            fields(self.read(d / "model/export.json"), prompts=meta["prompts"], sequence_length=128)
        converter = "compile_partition.py" if family in PARTITIONS else "convert_int8.py"
        for name in (
            "LICENSE.model-zoo",
            "NOTICE.md",
            ".gitignore",
            "conversion/README.md",
            "conversion/make_calibration.py",
            "conversion/" + converter,
            "benchmark.py",
            "verify_stereo.py" if stereo else "verify_api.py",
        ):
            self.file(d / name)
        for name in re.findall(
            r"\b((?:scripts|conversion)/[\w/.-]+\.py)\b", self.text(d / "conversion/README.md")
        ):
            self.file(d / relative(name))
        if stereo:
            self.file(d / "conversion/raft-performance.patch")
        calib = d / "conversion/calibration"
        if stereo:
            pairs = self.text(calib / "image_pairs.txt").splitlines()
            require(len(pairs) == 20, "expected 20 calibration pairs")
            for row in pairs:
                pair = row.split()
                require(len(set(pair)) == len(pair) == 2, "invalid calibration pair")
                for value in pair:
                    self.file(calib / relative(value))
        else:
            require(
                len([self.file(p) for p in calib.glob("*.jpg")]) == 20, "expected 20 calibration images"
            )
        for p in (
            list(d.glob("*.py"))
            + list((d / "scripts").glob("*.py"))
            + list((d / "conversion").rglob("*.py"))
        ):
            source = self.text(p)
            ast.parse(source, filename=p.name)
            require(not OLD.search(source), "legacy platform reference in " + str(p.relative_to(d)))
        require(
            self.text(d / "requirements.txt")
            == self.text(self.root / "runtime/rk3572/requirements.txt"),
            "requirements differ from the shared runtime",
        )
        web, ui = self.text(d / "web_detection.py"), self.text(d / "index.html")
        engine = self.text(d / ("special_engine.py" if special else "engine.py"))
        require(
            re.search(r"init_runtime\(\s*target=['\"]rk3572['\"],\s*core_mask=core_mask", engine),
            "wrong native engine target or core",
        )
        require("RK3572" in ui and not OLD.search(ui), "wrong UI platform")
        require(
            "/api/health" in ui and ("/api/sample" if stereo else "/api/video/upload") in ui,
            "missing UI health or input controls",
        )
        for token in (
            "--variant",
            "MODEL_VARIANT",
            "--core_mask",
            "/api/health",
            "/api/predict",
            "/api/models/" + family + "/predict",
            "rk3572",
        ):
            require(token in web, "Web service missing " + token)
        if not stereo:
            require(
                all(
                    x in web
                    for x in (
                        "--camera_id",
                        "--rtsp",
                        "--video",
                        "/api/video/upload",
                        "/api/video/analyze",
                        "/api/video/download/",
                    )
                ),
                "missing video features",
            )
        routes = re.findall(r"""@app\.(?:get|post)\(['"]([^'"]+)""", web)
        for route in re.findall(r"""['"](/api/[A-Za-z_0-9/-]+)""", ui):
            require(
                any(r == route or r.startswith(route + "{") for r in routes), "missing UI route " + route
            )
        for element in re.findall(r"""getElementById\(['"]([^'"]+)['"]\)""", ui):
            require(
                re.search(r"""\bid=['"]""" + re.escape(element) + """['"]""", ui),
                "missing UI element " + element,
            )
        compose = self.text(d / "compose.yaml")
        docker = self.text(self.root / ("docker/rk3572/" + family + ".dockerfile"))
        require(not OLD.search(compose + docker), "legacy container settings")
        for token in (
            "context: .",
            "dockerfile: ../../docker/rk3572/" + family + ".dockerfile",
            "image: " + meta["image"] + ":local",
            "network_mode: host",
            "MODEL_VARIANT:-" + meta["default_variant"] + "}",
        ):
            require(token in compose, "compose missing " + token)
        require("privileged: true" in compose or "/dev/rknpu3" in compose, "NPU not exposed")
        for token in (
            "ARG RK3572_BASE_IMAGE=ghcr.io/seeed-projects/recomputer-rk-cv/" + meta["runtime_base"],
            "FROM $" + "{RK3572_BASE_IMAGE}",
            "WORKDIR /app",
            "COPY . .",
            "sha256sum -c SHA256SUMS",
            "EXPOSE 8000",
            "/api/health",
        ):
            require(token in docker, "Dockerfile missing " + token)
        cmd = json.loads(re.findall(r"^CMD (.+)$", docker, re.M)[-1])
        require(
            cmd == ["python3", "web_detection.py"] + ([] if stereo else ["--video", "video/test.mp4"]),
            "incorrect Docker start command",
        )
        runtime_files = ["web_detection.py", "engine.py", "project.json", "index.html", "SHA256SUMS"]
        if special:
            runtime_files.append("special_engine.py")
        if family == "qaclip":
            runtime_files.append("scripts/prepare_assets.py")
            require(
                "scripts/prepare_assets.py" in docker and "COPY --from=assets" in docker,
                "missing QA-CLIP asset assembly",
            )
        rules = self.text(d / ".dockerignore").splitlines()
        for name in runtime_files:
            require(not ignored(name, rules), "required Docker input excluded " + name)
            if name != "SHA256SUMS":
                self.file(d / name)

    def conversion(self, d, name, hashes):
        receipt = self.read(d / "conversion" / (name + ".json"))
        fields(
            receipt,
            name=name,
            toolkit=SDK,
            do_quantization=True,
            hashes=[hashes[".rknn"], hashes[".weight"]],
        )
        fields(receipt["config"], target_platform="rk3572", core_num=1, quantized_dtype="w8a8")
        require(receipt["calibration_samples"] > 0, "no calibration samples")
        if name != "qaclip-text":
            fields(receipt, calibration_samples=20)
        for key in ("onnx_sha256", "checkpoint_sha256", "calibration_list_sha256"):
            if key == "onnx_sha256" or key in receipt:
                require(SHA.fullmatch(receipt[key]), "invalid " + key)
        if "stage" in receipt:
            fields(receipt, stage=name)

    def project(self, family):
        d = self.root / "src" / ("rk3572_" + family.replace("-", "_"))
        meta = self.read(d / "project.json")
        self.run(family + "/source", self.sources, d, family, meta)
        assets = {"model/" + relative(meta["labels"])}
        if family == "raft-stereo":
            assets.update(("model/xt_left.jpg", "model/xt_right.jpg"))
        else:
            assets.add("video/test.mp4")
            require(self.hash(d / "video/test.mp4") == video_sha256(family), "unexpected test video for " + family)
        if family == "qaclip":
            assets.update(
                (
                    "model/export.json",
                    "model/tokenizer/vocab.txt",
                    "model/tokenizer/tokenizer_config.json",
                    "model/tokenizer/special_tokens_map.json",
                )
            )
        elif family != "raft-stereo":
            assets.add("model/sample.jpg")
        for name in assets:
            self.file(d / name)
        if self.args.source_only:
            return
        generated = set()
        if family == "qaclip":
            self.chunks(d)
            generated.add(WEIGHT)
            assets.update(("model/word_embeddings.npy", "model/qaclip-vision.parts.json"))
        names = PARTITIONS.get(family, VARIANTS[family])
        expected = {"model/" + n + ext for n in names for ext in (".rknn", ".weight")}
        actual = {
            p.relative_to(d).as_posix()
            for p in (d / "model").rglob("*")
            if p.suffix in (".rknn", ".weight")
        }
        require(
            actual | generated == expected,
            "missing or extra artifacts: " + str(sorted((actual | generated) ^ expected)),
        )
        assets.update(expected)
        self.run(family + "/checksums", self.manifest, d, "SHA256SUMS", assets, generated)
        hashes = {}
        for name in names:
            hashes[name] = {ext: self.hash(d / "model" / (name + ext)) for ext in (".rknn", ".weight")}
            self.run(name + "/conversion", self.conversion, d, name, hashes[name])
        if self.args.skip_board:
            return
        for variant in VARIANTS[family]:
            pairs = hashes if family in PARTITIONS else {variant: hashes[variant]}
            self.run(variant + "/board", self.board, d, family, variant, meta, pairs)

    def board(self, d, family, variant, meta, pairs):
        v = d / "validation"
        status = self.read(v / ("status-" + variant + ".json"))
        fields(
            status,
            family=family,
            variant=variant,
            platform="rk3572",
            status="passed",
            mode="full",
            artifact_hashes=pairs,
        )
        require(
            status["kernel"] and status["python"].startswith("3.11."), "missing kernel or Python version"
        )
        b = self.read(v / ("benchmark-" + variant + ".json"))
        fields(b, target_platform="rk3572", variant=variant, artifact_hashes=pairs)
        require(
            b["quantization"].lower() == "w8a8" and int(str(b["core_mask"]), 0) == 1, "bad dtype or core"
        )
        require(
            b["host_arch"] in ("aarch64", "arm64") and b["measured_at_utc"] and SDK in b["runtime"],
            "missing native benchmark details",
        )
        require(b["frames"] > 0 and b["warmup"] >= 0, "invalid benchmark counts")
        for phase in ("runtime", "pipeline"):
            times = b[phase + "_samples_ms"]
            require(
                len(times) == b["frames"]
                and all(math.isfinite(t) and t > 0 for t in times)
                and math.isclose(b[phase + "_fps"], 1000 * len(times) / sum(times), rel_tol=1e-4),
                "invalid samples or FPS for " + phase,
            )
        times = sorted(b["runtime_samples_ms"])
        pos = (len(times) - 1) * 0.95
        p95 = times[int(pos)] + (pos - int(pos)) * (times[math.ceil(pos)] - times[int(pos)])
        require(math.isclose(b["runtime_p95_ms"], p95, rel_tol=1e-4), "invalid runtime P95")
        fields(
            status["benchmark"],
            **{k: b[k] for k in ("runtime_fps", "pipeline_fps", "runtime_p95_ms", "warmup", "frames")},
        )
        for name in ("benchmark-", "preview-"):
            self.file(v / (name + variant + ".jpg"))
        stereo = family == "raft-stereo"
        if stereo:
            fields(
                b,
                paired_inputs=2,
                iterations=1,
                left_sha256=self.hash(d / "model/xt_left.jpg"),
                right_sha256=self.hash(d / "model/xt_right.jpg"),
            )
        else:
            fields(b, source_video_sha256=video_sha256(family))
        if meta.get("smoke_expected_ids"):
            self.file(v / ("benchmark-" + variant + ".smoke.jpg"))
            smoke = b["smoke"]
            require(
                set(meta["smoke_expected_ids"]).issubset(smoke["actual_class_ids"]), "sample classes"
            )
            if family == "yolo26-segment":
                require(any(p.get("segments") for p in smoke["predictions"]), "missing segmentation")
            if family == "yolo26-pose":
                require(
                    any(len(p.get("keypoints", [])) == 17 for p in smoke["predictions"]), "missing pose"
                )
        if stereo:
            pred = b["last_predictions"][0]
            fields(pred, kind="disparity")
            require(
                0 < pred["valid_fraction"] <= 1 and pred["maximum"] > pred["minimum"],
                "invalid disparity output",
            )
        if family == "qaclip":
            fields(b, text_prompts=meta["prompts"])
            require(
                len(b["last_predictions"]) == len(meta["prompts"]) and b["text_setup_ms"] > 0,
                "missing text or vision output",
            )
        api = self.read(v / ("api-" + variant + ".json"))
        for health in (api["health"], api["final_health"]):
            fields(health, model=variant, status="ok", accelerator="rk3572", quantization="w8a8")
            require(
                not health.get("preview_error") and SDK in health["runtime"],
                "unhealthy preview or wrong runtime",
            )
        require(api["final_health"]["inference_count"] > 0, "no Web inferences")
        checks = (
            dict(paired_upload=True, sample_jpeg=True, missing_input_status=422)
            if stereo
            else dict(
                snapshot=True,
                mjpeg=True,
                concurrent_identical_predictions=8,
                invalid_threshold_status=422,
                invalid_media_status=400,
                offline_video_frames=3,
            )
        )
        fields(api, **checks)
        fields(status["api"], **checks)
        if family == "qaclip":
            require(len(api["prompt_update"]["prompts"]) == 2, "prompt update")
        if not self.args.skip_docs:
            for filename in ("README.md", "README_zh.md"):
                text = self.text(d / filename)
                require(
                    meta["image"] + ":latest" in text and "--variant " + variant in text,
                    filename + " missing launch command",
                )
                prefix = "| `{}` |".format(variant)
                row = next((s for s in text.splitlines() if s.startswith(prefix)), "")
                expected = "{warmup} + {frames} | {runtime_fps:.2f} | {pipeline_fps:.2f} | {runtime_p95_ms:.2f}".format(
                    **b
                )
                require(expected in row, filename + " missing or stale benchmark")

    def workflow(self):
        workflow = self.text(self.root / ".github/workflows/docker-build-rk3572.yml")
        for token in (
            "workflow_dispatch:",
            "linux/arm64",
            "runtime/rk3572",
            "docker/rk3572",
            "RK3572_BASE_IMAGE",
            "sha256sum",
            "prepare_assets.py",
        ):
            require(token in workflow, "missing workflow entry " + token)
        for family in VARIANTS:
            require(workflow.count(family) >= 2, "missing workflow project " + family)

    def git(self):
        if not (self.root / ".git").exists() or not shutil.which("git"):
            require(not self.args.require_tracked, "--require-tracked needs a Git working tree and git")
            print("SKIP Git ignore and attribute checks (no .git or git)")
            return

        def git(*args, paths=False, codes=(0,)):
            data = ("\0".join(sorted(self.required)) + "\0").encode() if paths else None
            proc = subprocess.run(
                ["git", "--no-optional-locks", *args],
                input=data,
                cwd=self.root,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            require(proc.returncode in codes, proc.stderr.decode(errors="replace"))
            return proc.stdout.decode(errors="replace").strip("\0").split("\0") if proc.stdout else []

        missing = git("check-ignore", "-z", "--stdin", paths=True, codes=(0, 1))
        require(not missing, "required files ignored: " + ", ".join(missing[:10]))
        attrs = git("check-attr", "-z", "--stdin", "filter", paths=True)
        lfs = [p for p, val in zip(attrs[::3], attrs[2::3]) if val == "lfs"]
        require(not lfs, "workflow uses lfs: false but files use LFS: " + ", ".join(lfs[:10]))
        if self.args.require_tracked:
            missing = self.required - set(git("ls-files", "-z"))
            require(not missing, "untracked required paths: " + ", ".join(sorted(missing)[:10]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--family", "--families", nargs="+", choices=list(VARIANTS))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--source-only", action="store_true", help="check launcher, source, Docker and sample assets"
    )
    mode.add_argument(
        "--skip-board", action="store_true", help="omit board evidence and generated README checks"
    )
    parser.add_argument(
        "--skip-docs", action="store_true", help="run before generating bilingual READMEs"
    )
    parser.add_argument(
        "--require-tracked", action="store_true", help="require every input to be tracked by Git"
    )
    args = parser.parse_args()
    audit = Audit(args)
    families = list(dict.fromkeys(args.family or VARIANTS))
    audit.run("runtime", audit.runtime)
    audit.run("workflow", audit.workflow)
    for family in families:
        audit.run(family, audit.project, family)
    audit.run("git", audit.git)
    for error in audit.errors:
        print("FAIL", error, file=sys.stderr)
    mode = (
        "source only"
        if args.source_only
        else "assets"
        if args.skip_board
        else "assets + native evidence"
    )
    print(
        "{} [{}] scope: {} projects, {} variants, {} pairs. {} required paths, {} failures.".format(
            "FAIL" if audit.errors else "PASS",
            mode,
            len(families),
            sum(len(VARIANTS[f]) for f in families),
            sum(len(PARTITIONS.get(f, VARIANTS[f])) for f in families),
            len(audit.required),
            len(audit.errors),
        )
    )
    return int(bool(audit.errors))


if __name__ == "__main__":
    sys.exit(main())
