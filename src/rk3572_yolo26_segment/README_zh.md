# YOLO26 Segment · RK3572

[English](README.md) | 中文

对 COCO 80 类目标做实例分割。预览叠加掩膜，API 返回各实例的多边形。

默认型号 `yolo26n-seg` · RGB 640 × 640 · INT8 W8A8 · RKNN3 Lite 1.1.0 · `core_mask=0x1`

**RK3572 实机网页快照** · [yolo26n-seg](validation/preview-yolo26n-seg.jpg) · [yolo26s-seg](validation/preview-yolo26s-seg.jpg) · [yolo26m-seg](validation/preview-yolo26m-seg.jpg)

**RKNN3 Toolkit 模拟器预览** · [yolo26n-seg](validation/simulator/yolo26n-seg.jpg) · [yolo26s-seg](validation/simulator/yolo26s-seg.jpg) · [yolo26m-seg](validation/simulator/yolo26m-seg.jpg)

## 板端原生运行

需要 RK3572 的 ARM64 Linux、原厂驱动及 `/dev/rknpu3`。从仓库根目录执行，使用已配好的 Python 3.11 环境 `.venv`。首次安装可参考[运行时说明](../../runtime/rk3572/README.md)。

```bash
cd src/rk3572_yolo26_segment
sudo -H ../../.venv/bin/python ../../runtime/rk3572/runtime.py doctor
sudo -H ../../.venv/bin/python ../../runtime/rk3572/runtime.py python3 web_detection.py --variant yolo26n-seg --video video/test.mp4
```

访问 `http://<开发板IP>:8000`，接口文档在 `/docs`。切换型号或跑基准前按 **Ctrl+C** 停止当前演示。

## RK3572 原生实测

| 型号 | 原生验收 | 预热 + 计时 | 推理 FPS | 全流程 FPS | 推理 P95 (ms) |
|---|---|---:|---:|---:|---:|
| `yolo26n-seg` | 基准和 Web 通过 | 5 + 30 | 28.35 | 3.38 | 42.21 |
| `yolo26s-seg` | 基准和 Web 通过 | 5 + 30 | 17.98 | 2.22 | 63.71 |
| `yolo26m-seg` | 基准和 Web 通过 | 5 + 30 | 8.46 | 1.92 | 122.04 |

推理 FPS 按 RKNN3 同步推理耗时计算。全流程包含解码、预处理、推理、后处理、绘制和 JPEG 编码，跳过网络传输及预览限速。

查看[验收记录](../../docs/rk3572/ACCEPTANCE_zh.md)和[全部实测数据](../../docs/rk3572/RK3572_FPS.csv)。在同一项目目录复测，结果写入 `workspace/`。

```bash
sudo -H ../../.venv/bin/python ../../runtime/rk3572/runtime.py python3 benchmark.py \
  --variant yolo26n-seg --warmup 5 --frames 30 --output workspace/benchmark-yolo26n-seg.json
```

## Docker 快速部署

> [RK3572 工作流](https://github.com/Seeed-Projects/reComputer-RK-CV/actions/workflows/docker-build-rk3572.yml) 在 `main` 分支构建成功后更新 ARM64 镜像的 `latest` 标签。

#### 步骤 A · 拉取镜像

```bash
sudo docker pull ghcr.io/seeed-projects/recomputer-rk-cv/rk3572-yolo26-segment:latest
```

#### 步骤 B · 一键运行

每次只运行一条。`--net=host` 使用开发板的 8000 端口。`--privileged` 授予容器广泛的主机设备访问权限，请使用可信镜像和网络。

**`yolo26n-seg`**（默认）

```bash
sudo docker run --rm --name rk3572-yolo26-segment \
  --privileged --net=host \
  -e PYTHONUNBUFFERED=1 -e RKNN_LOG_LEVEL=0 \
  ghcr.io/seeed-projects/recomputer-rk-cv/rk3572-yolo26-segment:latest \
  python3 web_detection.py --variant yolo26n-seg \
    --model_path model/yolo26n-seg.rknn --weight_path model/yolo26n-seg.weight --video video/test.mp4
```

**`yolo26s-seg`**

```bash
sudo docker run --rm --name rk3572-yolo26-segment \
  --privileged --net=host \
  -e PYTHONUNBUFFERED=1 -e RKNN_LOG_LEVEL=0 \
  ghcr.io/seeed-projects/recomputer-rk-cv/rk3572-yolo26-segment:latest \
  python3 web_detection.py --variant yolo26s-seg --video video/test.mp4
```

**`yolo26m-seg`**

```bash
sudo docker run --rm --name rk3572-yolo26-segment \
  --privileged --net=host \
  -e PYTHONUNBUFFERED=1 -e RKNN_LOG_LEVEL=0 \
  ghcr.io/seeed-projects/recomputer-rk-cv/rk3572-yolo26-segment:latest \
  python3 web_detection.py --variant yolo26m-seg --video video/test.mp4
```

## 视频输入与结果下载

`--video video/test.mp4` 循环播放内置车流视频。切换输入时将其替换为下列一项。单独指定 `--variant` 即可自动匹配模型文件。

- `--camera_id -1` 关闭实时预览。进入 **Local Video Analysis → Upload → Analyze → Download**，下载结果 MP4。请在容器退出前下载，或在镜像名前添加 `-v "$(pwd)/workspace:/app/workspace"` 保存文件。
- `--camera_id 0` 使用可用的 `/dev/video0`。Docker 运行时在镜像名前添加 `--device /dev/video0:/dev/video0`。
- `--rtsp 'rtsp://host/path'` 接入可访问的 RTSP 流。

<details><summary>展开 Docker 上传与摄像头一键命令</summary>

**仅离线上传**

```bash
sudo docker run --rm --name rk3572-yolo26-segment \
  --privileged --net=host \
  -e PYTHONUNBUFFERED=1 -e RKNN_LOG_LEVEL=0 \
  ghcr.io/seeed-projects/recomputer-rk-cv/rk3572-yolo26-segment:latest \
  python3 web_detection.py --variant yolo26n-seg --camera_id -1
```

**USB 摄像头**

```bash
sudo docker run --rm --name rk3572-yolo26-segment \
  --privileged --net=host \
  -e PYTHONUNBUFFERED=1 -e RKNN_LOG_LEVEL=0 \
  --device /dev/video0:/dev/video0 \
  ghcr.io/seeed-projects/recomputer-rk-cv/rk3572-yolo26-segment:latest \
  python3 web_detection.py --variant yolo26n-seg --camera_id 0
```

</details>

修改标签显示名时，保持 `model/coco_80_labels_list.txt` 的行数和顺序。在镜像名前添加 `-v "$(pwd)/class_config.txt:/app/class_config.txt:ro"`，命令末尾追加 `--class_path /app/class_config.txt`。仅更改显示名称。

## API 与排查

在开发板的另一个终端中进入本项目目录执行。

```bash
curl -fsS http://127.0.0.1:8000/api/health
curl -fsS -F file=@model/sample.jpg http://127.0.0.1:8000/api/predict
```

- `NPU_DEVICE_MISSING` 或 `NPU_NOT_FOUND` — 用 `ls -l /dev/rknpu3` 检查设备节点，核对驱动与权限后重跑 `doctor`。`NATIVE_DEVICE_FOUND` 仅表示枚举成功。
- `Address already in use` — 用 `sudo ss -ltnp 'sport = :8000'` 检查占用，停止前一个演示。原生模式也可追加 `--port 8001` 并访问新端口。

参见[模型转换文件](conversion/)和[模型授权说明](NOTICE.md)。
