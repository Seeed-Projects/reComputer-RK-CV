#!/usr/bin/env python3
"""Render English and Chinese README files for each RK3572 project in a repository."""

import argparse
import json
import math
import re
from pathlib import Path

GHCR = "ghcr.io/seeed-projects/recomputer-rk-cv"
LAUNCH = "sudo -H ../../.venv/bin/python ../../runtime/rk3572/runtime.py"
VIDEO = "--video video/test.mp4"
TASKS = {
    "detect": (
        "Detect objects in 80 COCO classes and draw boxes, labels and confidence scores.",
        "检测 COCO 80 类目标，显示边界框、类别和置信度。",
    ),
    "yolo26-segment": (
        "Segment individual objects in 80 COCO classes. The preview overlays masks and the API returns polygons.",
        "对 COCO 80 类目标做实例分割。预览叠加掩膜，API 返回各实例的多边形。",
    ),
    "yolo26-pose": (
        "Estimate 17 body keypoints per person and draw each skeleton on the bundled pose video.",
        "为每个人估计 17 个身体关键点，在内置姿态视频上绘制人体骨架。",
    ),
    "classify": (
        "Classify the entire frame. The preview shows the five highest-scoring ImageNet labels.",
        "对整帧图像做分类，预览显示得分最高的 5 个 ImageNet 类别。",
    ),
    "qaclip": (
        "Rank Chinese prompts by image similarity. Enter one per line, select **Encode prompts**, then **Score current frame**. Preview indices start at zero.",
        "按图文相似度排列中文候选词。每行输入一条，点击 **Encode prompts** 编码，再用 **Score current frame** 查看得分。预览序号从 0 开始。",
    ),
    "raft-stereo": (
        "Estimate disparity from a stereo image pair with one fixed iteration. Converting disparity to distance requires the calibrated focal length and baseline.",
        "从左右目图像估计视差，固定迭代 1 次。换算实际距离需要相机标定的焦距与基线。",
    ),
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def code(text):
    return "```bash\n" + text + "\n```"


def status(project, meta, variant):
    """Accept only status reports for this exact RK3572 variant and task."""
    path = project / "validation" / f"status-{variant}.json"
    if not path.is_file():
        return "pending", None
    data = read(path)
    if (data.get("platform"), data.get("family"), data.get("variant")) != (
        "rk3572",
        meta["family"],
        variant,
    ):
        raise ValueError(f"Wrong board, family or variant in {path}")
    result = data["status"]
    mode = data["mode"]
    bench = data.get("benchmark")
    if bench is not None:
        if (
            not all(
                math.isfinite(bench[k]) and bench[k] > 0
                for k in ("runtime_fps", "pipeline_fps", "runtime_p95_ms", "frames")
            )
            or bench["warmup"] < 0
        ):
            raise ValueError(f"Invalid benchmark in {path}")
    if result == "passed":
        if (
            mode not in ("benchmark", "api", "full")
            or (mode != "api" and not bench)
            or (mode != "benchmark" and not data.get("api"))
        ):
            raise ValueError(f"Incomplete pass record in {path}")
        result = mode
    return result, bench


def table(results, tr):
    labels = {
        "pending": tr("Pending", "待验收"),
        "running": tr("Running", "进行中"),
        "failed": tr("Failed", "未通过"),
        "interrupted": tr("Interrupted", "已中断"),
        "benchmark": tr("Benchmark only", "仅基准通过"),
        "api": tr("API only", "仅 API 通过"),
        "full": tr("Benchmark + Web passed", "基准和 Web 通过"),
    }
    rows = [
        tr(
            "| Variant | Native checks | Warmup + timed | Runtime FPS | Pipeline FPS | Runtime P95 (ms) |",
            "| 型号 | 原生验收 | 预热 + 计时 | 推理 FPS | 全流程 FPS | 推理 P95 (ms) |",
        ),
        "|---|---|---:|---:|---:|---:|",
    ]
    for name, (state, bench) in results.items():
        values = "— | — | — | —"
        if bench:
            values = (
                "{warmup} + {frames} | {runtime_fps:.2f} | {pipeline_fps:.2f} | {runtime_p95_ms:.2f}"
            ).format(**bench)
        rows.append(f"| `{name}` | {labels[state]} | {values} |")
    return "\n".join(rows)


def web_args(meta, variant, source=VIDEO, explicit=False):
    args = f"python3 web_detection.py --variant {variant}"
    if meta["family"] == "raft-stereo":
        return args
    if explicit and not meta.get("model_files"):
        args += f" \\\n    --model_path model/{variant}.rknn --weight_path model/{variant}.weight"
    return f"{args} {source}"


def docker(meta, variant, source=VIDEO, explicit=False):
    opts = [
        f"sudo docker run --rm --name {meta['image']}",
        "--privileged --net=host",
        "-e PYTHONUNBUFFERED=1 -e RKNN_LOG_LEVEL=0",
    ]
    if source == "--camera_id 0":
        opts.append("--device /dev/video0:/dev/video0")
    opts.extend([f"{GHCR}/{meta['image']}:latest", web_args(meta, variant, source, explicit)])
    return code(" \\\n  ".join(opts))


def render(project, meta, results, zh=False):
    def tr(en, cn):
        return cn if zh else en

    family = meta["family"]
    stereo = family == "raft-stereo"
    qa = family == "qaclip"
    default = meta["default_variant"]
    image = f"{GHCR}/{meta['image']}:latest"
    task = "classify" if family in ("mobilenetv2", "resnet") else family
    if family in ("yolov5", "yolov6", "yolov8", "yolo26"):
        task = "detect"
    shape = meta.get("input_shape", [1, 224, 224, 3] if task == "classify" else [1, 640, 640, 3])
    size = ("2 × " if stereo else "") + f"{shape[2]} × {shape[1]}"
    version = meta["runtime_version"]
    docs = [
        f"# {meta['title']} · RK3572",
        tr("English | [中文](README_zh.md)", "[English](README.md) | 中文"),
        tr(*TASKS[task]),
        tr(
            f"Default `{default}` · RGB {size} · INT8 W8A8 · RKNN3 Lite {version} · `core_mask=0x1`",
            f"默认型号 `{default}` · RGB {size} · INT8 W8A8 · RKNN3 Lite {version} · `core_mask=0x1`",
        ),
    ]
    verified = [name for name, (state, _) in results.items() if state == "full"
                and (project / "validation" / ("preview-" + name + ".jpg")).is_file()]
    if verified:
        detail = " · ".join(f"[{name}](validation/preview-{name}.jpg)" for name in verified)
        docs.append(tr("**RK3572 Web snapshots** · ", "**RK3572 实机网页快照** · ") + detail)
    sims = [
        name
        for name in meta["variants"]
        if (project / "validation/simulator" / (name + ".json")).is_file()
    ]
    if sims:
        detail = " · ".join(f"[{name}](validation/simulator/{name}.jpg)" for name in sims)
        docs.append(
            tr("**RKNN3 Toolkit simulator previews** · ", "**RKNN3 Toolkit 模拟器预览** · ") + detail
        )
    if qa:
        files = tr(", ", "、").join(f"`{name}`" for name in meta["model_files"])
        docs.append(
            tr(
                f"The app loads the `.rknn` / `.weight` pairs for {files} automatically.",
                f"服务自动加载 {files} 各自配套的 `.rknn` 和 `.weight` 文件。",
            )
        )
    docs.extend(
        [
            "## " + tr("Run on the board", "板端原生运行"),
            tr(
                "Use ARM64 Linux on RK3572 with the vendor driver and `/dev/rknpu3`. From the repository root, use the prepared Python 3.11 environment in `.venv`. For a fresh setup, see the [runtime guide](../../runtime/rk3572/README.md) for the Python setup.",
                "需要 RK3572 的 ARM64 Linux、原厂驱动及 `/dev/rknpu3`。从仓库根目录执行，使用已配好的 Python 3.11 环境 `.venv`。首次安装可参考[运行时说明](../../runtime/rk3572/README.md)。",
            ),
            code(
                f"cd src/{project.name}\n"
                + ("../../.venv/bin/python scripts/prepare_assets.py\n" if qa else "")
                + f"{LAUNCH} doctor\n{LAUNCH} {web_args(meta, default)}"
            ),
            tr(
                "Open `http://<board-IP>:8000`. API docs are at `/docs`. Stop the current demo with **Ctrl+C** before switching variants or running a benchmark.",
                "访问 `http://<开发板IP>:8000`，接口文档在 `/docs`。切换型号或跑基准前按 **Ctrl+C** 停止当前演示。",
            ),
            "## " + tr("Native RK3572 benchmarks", "RK3572 原生实测"),
            table(results, tr),
        ]
    )
    if stereo:
        note = tr(
            "FPS counts pairs per second using `model/xt_left.jpg` and `model/xt_right.jpg`.",
            "重复使用 `model/xt_left.jpg` 和 `model/xt_right.jpg`，FPS 按每秒图像对数计算。",
        )
    elif qa:
        note = tr(
            "Text is cached before timing. Runtime FPS covers the vision encoder. The pipeline includes similarity scoring.",
            "提示词预先编码并缓存。推理 FPS 仅计视觉编码器，全流程包含相似度计算。",
        )
    elif family == "yolo26-pose":
        note = tr(
            "Benchmarks use the pose clip from `src/rk3576_yolov8_pose/video/test.mp4`. Runtime FPS measures synchronous RKNN3 inference.",
            "测试视频取自 `src/rk3576_yolov8_pose/video/test.mp4`。推理 FPS 按 RKNN3 同步推理耗时计算。",
        )
    else:
        note = tr(
            "Runtime FPS measures synchronous RKNN3 inference.", "推理 FPS 按 RKNN3 同步推理耗时计算。"
        )
    docs.extend(
        [
            note
            + tr(
                " The pipeline includes decoding, preprocessing, inference, postprocessing, rendering and JPEG encoding. HTTP and preview pacing are excluded.",
                "全流程包含解码、预处理、推理、后处理、绘制和 JPEG 编码，跳过网络传输及预览限速。",
            ),
            tr(
                "See the [test report](../../docs/rk3572/ACCEPTANCE_zh.md) and [all measurements](../../docs/rk3572/RK3572_FPS.csv). Repeat from this project directory. The result goes to `workspace/`.",
                "查看[验收记录](../../docs/rk3572/ACCEPTANCE_zh.md)和[全部实测数据](../../docs/rk3572/RK3572_FPS.csv)。在同一项目目录复测，结果写入 `workspace/`。",
            ),
            code(
                f"{LAUNCH} python3 benchmark.py \\\n  --variant {default} --warmup 5 --frames 30 --output workspace/benchmark-{default}.json"
            ),
            "## " + tr("Docker quick start", "Docker 快速部署"),
            tr(
                "> The [RK3572 workflow](https://github.com/Seeed-Projects/reComputer-RK-CV/actions/workflows/docker-build-rk3572.yml) publishes the ARM64 image with the `latest` tag on successful builds from `main`.",
                "> [RK3572 工作流](https://github.com/Seeed-Projects/reComputer-RK-CV/actions/workflows/docker-build-rk3572.yml) 在 `main` 分支构建成功后更新 ARM64 镜像的 `latest` 标签。",
            ),
            "#### " + tr("Step A · Pull the image", "步骤 A · 拉取镜像"),
            code(f"sudo docker pull {image}"),
            "#### " + tr("Step B · One-command run", "步骤 B · 一键运行"),
            tr(
                "Run one command at a time. `--net=host` serves the UI on port 8000. `--privileged` grants broad host device access. Use a trusted image on a trusted network.",
                "每次只运行一条。`--net=host` 使用开发板的 8000 端口。`--privileged` 授予容器广泛的主机设备访问权限，请使用可信镜像和网络。",
            ),
        ]
    )
    variants = [default] + [v for v in meta["variants"] if v != default]
    for v in variants:
        docs.append(f"**`{v}`**" + (tr(" (default)", "（默认）") if v == default else ""))
        docs.append(docker(meta, v, explicit=v == default))
    if stereo:
        docs.extend(
            [
                "## " + tr("Stereo input", "双目输入"),
                tr(
                    "The page loads the sample pair automatically. Select synchronized, rectified images of equal size under **Left image** and **Right image**, then click **Estimate disparity**. This service accepts still pairs only. Video and live cameras are unsupported.",
                    "页面默认预览样例图像对。分别在 **Left image** 与 **Right image** 选择同步、已校正且同尺寸的图像，点击 **Estimate disparity**。当前仅支持成对图片，暂不支持视频或实时摄像头。",
                ),
            ]
        )
    else:
        clip = tr("pose", "姿态") if family == "yolo26-pose" else tr("traffic", "车流")
        docs.extend(
            [
                "## " + tr("Video sources and downloads", "视频输入与结果下载"),
                tr(
                    f"`--video video/test.mp4` loops the bundled {clip} clip. Replace this argument with one option below. `--variant` automatically selects the matching model files.",
                    f"`--video video/test.mp4` 循环播放内置{clip}视频。切换输入时将其替换为下列一项。单独指定 `--variant` 即可自动匹配模型文件。",
                ),
                tr(
                    '- `--camera_id -1` opens the upload UI without live preview. Choose **Local Video Analysis → Upload → Analyze → Download** to save the result MP4. Download before the container exits, or add `-v "$(pwd)/workspace:/app/workspace"` before the image name to persist files.\n'
                    "- `--camera_id 0` selects an available camera at `/dev/video0`. In Docker, insert `--device /dev/video0:/dev/video0` before the image name.\n"
                    "- `--rtsp 'rtsp://host/path'` opens a reachable stream.",
                    '- `--camera_id -1` 关闭实时预览。进入 **Local Video Analysis → Upload → Analyze → Download**，下载结果 MP4。请在容器退出前下载，或在镜像名前添加 `-v "$(pwd)/workspace:/app/workspace"` 保存文件。\n'
                    "- `--camera_id 0` 使用可用的 `/dev/video0`。Docker 运行时在镜像名前添加 `--device /dev/video0:/dev/video0`。\n"
                    "- `--rtsp 'rtsp://host/path'` 接入可访问的 RTSP 流。",
                ),
                "<details><summary>"
                + tr("Copy Docker commands for uploads and cameras", "展开 Docker 上传与摄像头一键命令")
                + "</summary>",
                tr("**Upload only**", "**仅离线上传**"),
                docker(meta, default, "--camera_id -1"),
                tr("**USB camera**", "**USB 摄像头**"),
                docker(meta, default, "--camera_id 0"),
                "</details>",
            ]
        )
        if task in ("detect", "classify", "yolo26-segment"):
            docs.append(
                tr(
                    f'To rename labels, preserve the line count and order in `model/{meta["labels"]}`. Mount `-v "$(pwd)/class_config.txt:/app/class_config.txt:ro"` before the image name and append `--class_path /app/class_config.txt`. This only changes display names.',
                    f'修改标签显示名时，保持 `model/{meta["labels"]}` 的行数和顺序。在镜像名前添加 `-v "$(pwd)/class_config.txt:/app/class_config.txt:ro"`，命令末尾追加 `--class_path /app/class_config.txt`。仅更改显示名称。',
                )
            )
    request = "curl -fsS http://127.0.0.1:8000/api/health\n" + (
        "curl -fsS http://127.0.0.1:8000/api/sample -o disparity.jpg\n"
        "curl -fsS -F left=@model/xt_left.jpg -F right=@model/xt_right.jpg http://127.0.0.1:8000/api/predict"
        if stereo
        else "curl -fsS -F file=@model/sample.jpg http://127.0.0.1:8000/api/predict"
        if (project / "model/sample.jpg").is_file()
        else "curl -fsS -F video=@video/test.mp4 -F timestamp=1 http://127.0.0.1:8000/api/predict"
    )
    docs.extend(
        [
            "## " + tr("API and troubleshooting", "API 与排查"),
            tr(
                "Run these checks in a second board terminal, from this project directory.",
                "在开发板的另一个终端中进入本项目目录执行。",
            ),
            code(request),
            tr(
                "- `NPU_DEVICE_MISSING` or `NPU_NOT_FOUND` — check `ls -l /dev/rknpu3`, the board driver and device access. Run `doctor` again. `NATIVE_DEVICE_FOUND` confirms enumeration only.\n"
                "- `Address already in use` — check `sudo ss -ltnp 'sport = :8000'`. Stop the previous demo. Native mode also accepts `--port 8001`.",
                "- `NPU_DEVICE_MISSING` 或 `NPU_NOT_FOUND` — 用 `ls -l /dev/rknpu3` 检查设备节点，核对驱动与权限后重跑 `doctor`。`NATIVE_DEVICE_FOUND` 仅表示枚举成功。\n"
                "- `Address already in use` — 用 `sudo ss -ltnp 'sport = :8000'` 检查占用，停止前一个演示。原生模式也可追加 `--port 8001` 并访问新端口。",
            ),
            tr(
                "See [conversion files](conversion/) and [model notices](NOTICE.md).",
                "参见[模型转换文件](conversion/)和[模型授权说明](NOTICE.md)。",
            ),
        ]
    )
    return "\n\n".join(docs) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Absolute path of the repository containing src/")
    args = parser.parse_args()
    paths = sorted((args.root / "src").glob("rk3572_*/project.json"))
    if not args.root.is_absolute() or not paths:
        parser.error("Supply the absolute repository path containing src/rk3572_*/project.json")
    outputs = {}
    for path in paths:
        meta = read(path)
        project = path.parent
        if (
            meta["target_platform"] != "rk3572"
            or meta["quantization"].lower() != "w8a8"
            or meta["core_mask"] != 1
            or meta["default_variant"] not in meta["variants"]
            or not all(
                re.fullmatch("[a-z0-9][a-z0-9._-]*", s) for s in [*meta["variants"], meta["image"]]
            )
        ):
            raise ValueError(f"Unexpected RK3572 project metadata in {path}")
        results = {v: status(project, meta, v) for v in meta["variants"]}
        for zh, filename in ((False, "README.md"), (True, "README_zh.md")):
            outputs[project / filename] = render(project, meta, results, zh)
    for path, text in outputs.items():
        if not path.is_file() or path.read_text(encoding="utf-8") != text:
            path.write_text(text, encoding="utf-8")
    print(f"Rendered {len(outputs)} README files for {len(paths)} RK3572 projects.")


if __name__ == "__main__":
    main()
