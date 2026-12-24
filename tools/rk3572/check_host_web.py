"""Verify recorded CPU HTTP tests against the shipped source and the ONNX receipts."""

import argparse
import hashlib
import json
from pathlib import Path

from check_suite import VARIANTS, digest, video_sha256


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, label):
    if not condition:
        raise ValueError(label)


def check(project, evidence, variant, mode, meta):
    record = read(evidence / variant / (mode + ".json"))
    require(
        record["variant"] == variant
        and record["family"] == meta["family"]
        and record["mode"] == mode
        and record["status"] == "passed",
        "wrong result",
    )
    require(
        not record["hardware_inference"]
        and not record["rknn_inference"]
        and record["index_html"]
        and record["health_ok"],
        "unexpected backend or health",
    )
    for item, field in [
        ("web_detection.py", "service_sha256"),
        ("engine.py", "engine_sha256"),
        ("index.html", "ui_sha256"),
        ("special_engine.py", "special_engine_sha256"),
    ]:
        if (project / item).is_file():
            require(
                hashlib.sha256((project / item).read_bytes()).hexdigest() == record[field],
                item + " has changed",
            )
    names = meta.get("model_files", [variant])
    require(set(names) == set(record["inputs"]), "ONNX input set differs")
    # Older traffic-only reports predate input hashing. Require it on all
    # Pose reports, and verify it on any other report that records one.
    if meta["family"] == "yolo26-pose" or "source_video_sha256" in record:
        expected = video_sha256(meta["family"])
        require(record.get("source_video_sha256") == expected, "HTTP video source differs")
        require(digest(project / "video/test.mp4") == expected, "bundled HTTP video differs")
    for key in names:
        receipt = read(project / "conversion" / (key + ".json"))
        require(record["inputs"][key]["onnx_sha256"] == receipt["onnx_sha256"], "ONNX checksum differs")
    if mode == "preview":
        require(
            record["mjpeg"]
            and record["current_frame_prediction"]
            and record["concurrent_identical_predictions"] == 8,
            "preview test",
        )
    elif mode == "offline":
        require(
            not record["preview_enabled"]
            and record["progress"] == 100
            and record["download"]
            and record["upload"]
            and record["uploaded_frames"] == record["decoded_frames"] > 0,
            "offline test",
        )
        if meta["family"] == "qaclip":
            require(record["prompt_update"], "prompt update")
    else:
        require(
            record["paired_upload"]
            and record["valid_fraction"] > 0
            and record["missing_right_status"] == 422
            and record["invalid_image_status"] == 400,
            "stereo test",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--evidence", type=Path)
    args = parser.parse_args()
    folder = args.evidence or args.root / "docs/rk3572/host-web"
    summary = read(folder / "summary.json")["results"]
    expected = {
        name: {"stereo"} if family == "raft-stereo" else {"preview", "offline"}
        for family, names in VARIANTS.items()
        for name in names
    }
    require(set(summary) == set(expected), "HTTP summary does not match the model catalog")
    total = sum(len(modes) for modes in expected.values())
    failures = []
    count = 0
    for family, names in VARIANTS.items():
        path = args.root / "src" / ("rk3572_" + family.replace("-", "_")) / "project.json"
        meta = read(path)
        require(meta["family"] == family and meta["variants"] == names, "incorrect project metadata")
        for name in names:
            for mode in sorted(expected[name]):
                try:
                    require(summary[name].get(mode) == "passed", "no passing result")
                    check(path.parent, folder, name, mode, meta)
                    count += 1
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    failures.append(f"{name} {mode} {exc}")
    print(f"ONNX Runtime CPU HTTP tests validated: {count}/{total}")
    if failures or count != total:
        raise SystemExit("\n".join(failures) or "Unexpected number of reports")
