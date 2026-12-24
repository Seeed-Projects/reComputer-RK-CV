"""Verify local simulator evidence independently from RK3572 hardware validation."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from check_suite import PARTITIONS, VARIANTS


def require(ok, why):
    if not ok:
        raise ValueError(why)


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def verify(project, meta, variant):
    folder = project / "validation/simulator"
    rec = read(folder / (variant + ".json"))
    require(
        rec["status"] == "passed"
        and rec["variant"] == variant
        and rec["family"] == meta["family"]
        and rec["target"] == "rk3572"
        and rec["quantization"] == "w8a8"
        and rec["hardware_inference"] is False
        and "simulator" in rec["execution"],
        "invalid test mode",
    )
    preview = (folder / (variant + ".jpg")).read_bytes()
    require(preview.startswith(b"\xff\xd8") and preview.endswith(b"\xff\xd9"), "invalid JPEG")
    names = meta.get("model_files", [variant])
    require(set(names) == set(rec["artifacts"]), "artifact list mismatch")
    reference = project / "validation/reference"
    cpu = read(reference / (variant + ".json"))
    require(
        cpu["variant"] == variant and cpu["hardware_inference"] is False
        and cpu["source"] == rec["source"] and cpu["predictions"]
        and set(cpu["inputs"]) == set(names)
        and cpu["image_sha256"] == hashlib.sha256((reference / (variant + ".jpg")).read_bytes()).hexdigest()
        and cpu["simulator_record_sha256"] == hashlib.sha256((folder / (variant + ".json")).read_bytes()).hexdigest(),
        "ONNX reference mismatch, rerun compare_samples.py",
    )
    json.dumps(cpu, allow_nan=False)
    for name in names:
        receipt = read(project / "conversion" / (name + ".json"))
        a = rec["artifacts"][name]
        require(
            a["load_rknn_ok"]
            and cpu["inputs"][name]["onnx_sha256"] == a["onnx_sha256"]
            and a["onnx_sha256"] == receipt["onnx_sha256"]
            and a["packaged_sha256"] == receipt["hashes"] == a["rebuild_sha256"],
            name + " simulator build differs from conversion receipt",
        )
    preds = rec["predictions"]
    require(len(preds) > 0, "empty result")
    json.dumps(preds, allow_nan=False)
    ids = {item["class_id"] for item in preds if "class_id" in item}
    require(set(meta.get("smoke_expected_ids", [])) <= ids, "sample labels")
    family = meta["family"]
    if family == "yolo26-segment":
        require(any(item.get("segments") for item in preds), "missing polygon")
    if family == "yolo26-pose":
        require(any(len(item.get("keypoints", [])) == 17 for item in preds), "joint count")
    if family == "raft-stereo":
        pred = preds[0]
        require(
            pred["kind"] == "disparity"
            and 0 < pred["valid_fraction"] <= 1
            and pred["maximum"] > pred["minimum"],
            "invalid range",
        )
    if family == "qaclip":
        require(
            {item["class"] for item in preds} == set(meta["prompts"])
            and math.isclose(sum(item["confidence"] for item in preds), 1.0, abs_tol=1e-5),
            "invalid ranking",
        )
    return len(names)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.cwd())
    args = p.parse_args()
    failed, variants, pairs = [], 0, 0
    total = sum(map(len, VARIANTS.values()))
    total_pairs = sum(len(PARTITIONS.get(family, names)) for family, names in VARIANTS.items())
    for family, names in VARIANTS.items():
        project = args.root / "src" / ("rk3572_" + family.replace("-", "_")) / "project.json"
        meta = read(project)
        require(meta["family"] == family and meta["variants"] == names, "incorrect project metadata")
        for variant in names:
            try:
                pairs += verify(project.parent, meta, variant)
                variants += 1
            except (OSError, KeyError, ValueError, TypeError) as exc:
                failed.append(f"{variant} {exc}")
    print(f"Simulator evidence verified for {variants}/{total} variants, {pairs}/{total_pairs} model pairs.")
    if failed or (variants, pairs) != (total, total_pairs):
        raise SystemExit("\n".join(failed) or "Unexpected suite size")
