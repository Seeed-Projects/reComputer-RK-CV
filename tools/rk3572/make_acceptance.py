"""Rebuild the RK3572 Chinese report and CSV from complete board evidence.

Run from the repository root after updating the individual model READMEs.
--check compares the expected report and CSV without modifying the tree.
"""

import argparse
import csv
import json
from io import StringIO
from pathlib import Path

from check_suite import PARTITIONS, VARIANTS, Audit, digest, fields, require, video_sha256


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_extra(path, name, mode, family):
    d = read(path)
    fields(d, variant=name, status="passed", source_sha256=video_sha256(family))
    first, last = d["first_health"], d["final_health"]
    for h in (first, last):
        fields(h, status="ok", accelerator="rk3572", model=name, preview_enabled=(mode == "rtsp"))
        require(not h["preview_error"], str(path))
    require(last["inference_count"] > first["inference_count"], "No progress: " + name)
    if mode == "rtsp":
        fields(
            d,
            snapshot_changed=True,
            transport="TCP interleaved",
            snapshot_sha256=digest(path.with_suffix(".jpg")),
        )
        require(last["preview_frames"] - first["preview_frames"] >= 12, "Too few RTSP frames: " + name)
        require(
            {"OPTIONS", "DESCRIBE", "SETUP", "PLAY"}.issubset(d["methods"]), "RTSP handshake: " + name
        )
    else:
        fields(
            d,
            camera_id=-1,
            download=True,
            upload=True,
            decoded_frames=5,
            uploaded_frames=5,
            progress=100,
        )


def render(root):
    args = argparse.Namespace(root=root, skip_docs=False, skip_board=False, source_only=False)
    audit = Audit(args)
    audit.run("runtime", audit.runtime)
    for family in VARIANTS:
        audit.run(family, audit.project, family)
    require(not audit.errors, "\n".join(audit.errors))
    docs = root / "docs/rk3572"
    rows, table = [], []
    dates, kernels, versions = set(), set(), set()
    streams = 0
    for family in sorted(VARIANTS):
        sub = "rk3572_" + family.replace("-", "_")
        project = root / "src" / sub
        meta = read(project / "project.json")
        title = meta["title"]
        link = f"../../src/{sub}"
        val = link + "/validation"
        for name in meta["variants"]:
            r = read(project / "validation" / f"benchmark-{name}.json")
            s = read(project / "validation" / f"status-{name}.json")
            fields(r, warmup=5, frames=30)
            dates.add(r["measured_at_utc"][:10])
            kernels.add(s["kernel"])
            versions.add(s["python"])
            fps, full, ms = [f"{r[k]:.2f}" for k in ["runtime_fps", "pipeline_fps", "runtime_p95_ms"]]
            api = f"[通过]({val}/api-{name}.json)"
            pic = f"[末帧]({val}/benchmark-{name}.jpg) · [网页]({val}/preview-{name}.jpg)"
            key = f"[`{name}`]({val}/benchmark-{name}.json)"
            extra = []
            if family == "raft-stereo":
                extra = ["—", "—"]
                result = "—"
            else:
                for mode in ("rtsp", "offline"):
                    dest = f"{mode}/{name}-{mode}.json"
                    check_extra(docs / dest, name, mode, family)
                    extra.append(f"[通过]({dest})")
                streams += 1
                result = "通过"
            columns = [f"[{title}]({link}/README_zh.md)", key, fps, full, ms, api, *extra, pic]
            table.append("| " + " | ".join(columns) + " |")
            rows.append([title, name, "通过", fps, full, ms, result, result])
    total = sum(map(len, VARIANTS.values()))
    video_total = total - len(VARIANTS["raft-stereo"])
    pairs = sum(len(PARTITIONS.get(family, names)) for family, names in VARIANTS.items())
    require(len(rows) == total and streams == video_total, "Incomplete measurements")
    require(len(kernels) == 1 and len(versions) == 1, "Different board environments")
    kernel = kernels.pop()
    version = versions.pop()
    summary = f"{len(rows)}/{total} 个型号通过板端基准与 Web 测试，{streams}/{video_total} 通过 RTSP 回放，{streams}/{video_total} 通过关闭摄像头后的独立上传测试"
    output = StringIO(newline="")
    csv.writer(output).writerows(
        [
            [
                "项目",
                "型号",
                "板测及 Web",
                "推理 FPS",
                "全流程 FPS",
                "推理 P95 (ms)",
                "RTSP 回放",
                "独立上传",
            ],
            *rows,
        ]
    )
    intro = f"""# RK3572 视觉模型实机验收

**{summary}。**

- 测试平台为 reComputer RK3572，ARM64 Linux `{kernel}`，Python {version}，RKNN3 Lite 1.1.0，使用内置 NPU `/dev/rknpu3` 和 `core_mask=0x1`。测试日期为 {"、".join(sorted(dates)) or "待确认"}（UTC）。
- 共 {len(VARIANTS)} 个项目，{total} 个运行型号，{pairs} 对模型文件。全部以 RK3572 单核 INT8 W8A8 为目标。QA-CLIP 使用文本与视觉两个编码器。
- [下载实测表格](RK3572_FPS.csv) · [模型转换及 ONNX 同帧对照](PRECHECK_zh.md) · [运行环境与常见报错](../../runtime/rk3572/README.md)
- 仅验收原生部署。板上未发现 `/dev/video*`，物理摄像头未测。[镜像构建记录](https://github.com/Seeed-Projects/reComputer-RK-CV/actions/workflows/docker-build-rk3572.yml)单独列出，GHCR 拉取和容器运行不计入本次原生验收。

## 性能与功能

预热 5 帧后计时 30 帧，每次只跑一个型号。推理 FPS 按推理调用的累计时间计算。全流程另计解码、预处理、后处理、绘制和 JPEG 编码。两者都不含网络传输和网页限速。P95 表示第 95 百分位推理耗时，单位为毫秒。部分测试期间后台仍在传输文件。短测结果受系统负载、温度和视频内容影响。

点击项目查看运行命令，点击型号查看原始计时，点击通过状态查看对应的接口记录。

| 项目 | 型号 | 推理 FPS | 全流程 FPS | P95 (ms) | Web | RTSP | 独立上传 | 实机图 |
|---|---|---:|---:|---:|---|---|---|---|
"""
    tail = """
## 测试覆盖范围

- YOLO26 Pose 使用 `src/rk3576_yolov8_pose/video/test.mp4` 的副本，其余单目项目使用内置 1080p 车流视频。不同视频的全流程 FPS 受分辨率和画面内容影响。
- Web 测试检查页面、健康接口、快照、MJPEG、8 个并发预测、无效输入、3 帧上传分析与结果下载（以同一快照生成 320×180 短片）。独立上传另以 `--camera_id -1` 启动，确认不打开预览，上传各项目视频前 5 帧（缩放到 640×360）并解码下载的 MP4。
- RTSP 使用板端 `127.0.0.1` 回放同一视频，检查 RTSP over TCP 的 OPTIONS、DESCRIBE、SETUP、PLAY、至少 12 帧预览增量、快照变化及 NPU 推理次数。现场摄像机、网络抖动恢复能力需要另外验证。
- QA-CLIP 缓存文本向量后，推理 FPS 只计视觉网络调用，全流程包含相似度计算。型号 JSON 的 `text_setup_ms` 包含文本编码和切换到视觉网络的开销。
- RAFT-Stereo 用一对校正图片重复测试，每次固定一次迭代，单位为图像对每秒。Web 验证双图上传、样例 JPEG 和空请求返回 422。这个项目仅支持成对图片。
- 这些测试用于确认执行链路与短时速度，未测完整数据集精度。双目视差需结合标定参数换算成米制距离。YOLOv6 样例有低置信度误检，详见[量化对照](PRECHECK_zh.md)。

### 排查样片损坏

YOLO26 目标检测的独立上传测试曾出现 `moov atom not found`。板端车流样片不完整，恢复完整视频后重新验证了 n、s、m 三个尺寸。遇到相同报错时，在对应项目目录执行 `sha256sum -c SHA256SUMS`。如果 `video/test.mp4` 校验失败，从完整包恢复对应项目的样片，再执行一次校验。

## 快速复测

已部署板端项目使用以下命令预览 YOLO26n。浏览器打开 `http://<开发板IP>:8000`。切换到网页上传时将最后的 `--video video/test.mp4` 换成 `--camera_id -1`。按 Ctrl+C 退出。

```bash
cd ~/RK3572-CV/reComputer-RK-CV
sudo -H .venv/bin/python runtime/rk3572/runtime.py doctor
cd src/rk3572_yolo26
sudo -H ../../.venv/bin/python ../../runtime/rk3572/runtime.py python3 web_detection.py --variant yolo26n --video video/test.mp4
```

单型号复测在板端项目根目录执行。确保其他推理进程已停止。完整代码检出后，可用后两条命令独立复测视频输入。

```bash
cd ~/RK3572-CV/reComputer-RK-CV
sudo -H .venv/bin/python tools/rk3572/validate_board.py --root . --variants yolo26n --warmup 5 --frames 30
sudo -H .venv/bin/python tools/rk3572/verify_offline.py --variants yolo26n
sudo -H .venv/bin/python tools/rk3572/rtsp_loopback.py --variant yolo26n --out tools/rk3572/.work/rtsp
```

全部型号复测前，先还原 QA-CLIP 分片。去掉 `--variants yolo26n` 后，基准脚本按顺序运行全部可用型号。将各项目 `validation/` 的实测记录同步回完整仓库。独立测试结果从 `tools/rk3572/.work/{offline,rtsp}/` 同步到 `docs/rk3572/` 下对应目录，仅复制 JSON 和 JPEG。

在完整仓库根目录按以下顺序复核模型哈希和实测记录、更新双语说明，再复核模拟器与 Mac CPU 接口预检记录。最后一条命令根据完整记录生成验收表与 CSV。

```bash
python3 src/rk3572_qaclip/scripts/prepare_assets.py
python3 tools/rk3572/check_suite.py --root . --skip-docs
python3 tools/rk3572/make_readmes.py "$PWD"
python3 tools/rk3572/check_suite.py --root .
python3 tools/rk3572/check_simulator.py --root .
python3 tools/rk3572/check_host_web.py --root .
python3 tools/rk3572/make_acceptance.py --root .
```
"""
    report = intro + "\n".join(table) + "\n" + tail
    return {
        docs / "ACCEPTANCE_zh.md": report.encode("utf-8"),
        docs / "RK3572_FPS.csv": output.getvalue().encode("utf-8-sig"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for path, data in render(args.root.resolve()).items():
        if args.check:
            require(path.read_bytes() == data, "Stale report: " + str(path))
            print("Verified", path.name)
        else:
            path.write_bytes(data)
            print("Wrote", path.name)


if __name__ == "__main__":
    main()
