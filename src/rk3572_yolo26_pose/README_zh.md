# YOLO26 Pose · RK3572

[English](README.md) | 中文

为每个人估计 17 个身体关键点，在内置姿态视频上绘制人体骨架。

默认型号 `yolo26n-pose` · RGB 640 × 640 · INT8 W8A8 · RKNN3 Lite 1.1.0 · `core_mask=0x1`

**RK3572 实机网页快照** · [yolo26n-pose](validation/preview-yolo26n-pose.jpg) · [yolo26s-pose](validation/preview-yolo26s-pose.jpg) · [yolo26m-pose](validation/preview-yolo26m-pose.jpg)

**RKNN3 Toolkit 模拟器预览** · [yolo26n-pose](validation/simulator/yolo26n-pose.jpg) · [yolo26s-pose](validation/simulator/yolo26s-pose.jpg) · [yolo26m-pose](validation/simulator/yolo26m-pose.jpg)

## 板端原生运行

需要 RK3572 的 ARM64 Linux、原厂驱动及 `/dev/rknpu3`。从仓库根目录执行，使用已配好的 Python 3.11 环境 `.venv`。首次安装可参考[运行时说明](../../runtime/rk3572/README.md)。

```bash
cd src/rk3572_yolo26_pose
sudo -H ../../.venv/bin/python ../../runtime/rk3572/runtime.py doctor
sudo -H ../../.venv/bin/python ../../runtime/rk3572/runtime.py python3 web_detection.py --variant yolo26n-pose --video video/test.mp4
```

访问 `http://<开发板IP>:8000`，接口文档在 `/docs`。切换型号或跑基准前按 **Ctrl+C** 停止当前演示。

## RK3572 原生实测

| 型号 | 原生验收 | 预热 + 计时 | 推理 FPS | 全流程 FPS | 推理 P95 (ms) |
|---|---|---:|---:|---:|---:|
| `yolo26n-pose` | 基准和 Web 通过 | 5 + 30 | 54.74 | 15.52 | 20.22 |
| `yolo26s-pose` | 基准和 Web 通过 | 5 + 30 | 33.50 | 13.23 | 31.69 |
| `yolo26m-pose` | 基准和 Web 通过 | 5 + 30 | 14.90 | 8.59 | 69.14 |

测试视频取自 `src/rk3576_yolov8_pose/video/test.mp4`。推理 FPS 按 RKNN3 同步推理耗时计算。全流程包含解码、预处理、推理、后处理、绘制和 JPEG 编码，跳过网络传输及预览限速。

查看[验收记录](../../docs/rk3572/ACCEPTANCE_zh.md)和[全部实测数据](../../docs/rk3572/RK3572_FPS.csv)。在同一项目目录复测，结果写入 `workspace/`。

```bash
sudo -H ../../.venv/bin/python ../../runtime/rk3572/runtime.py python3 benchmark.py \
  --variant yolo26n-pose --warmup 5 --frames 30 --output workspace/benchmark-yolo26n-pose.json
```

## Docker 快速部署

> [RK3572 工作流](https://github.com/Seeed-Projects/reComputer-RK-CV/actions/workflows/docker-build-rk3572.yml) 在 `main` 分支构建成功后更新 ARM64 镜像的 `latest` 标签。

#### 步骤 A · 拉取镜像

```bash
sudo docker pull ghcr.io/seeed-projects/recomputer-rk-cv/rk3572-yolo26-pose:latest
```

#### 步骤 B · 一键运行

每次只运行一条。`--net=host` 使用开发板的 8000 端口。`--privileged` 授予容器广泛的主机设备访问权限，请使用可信镜像和网络。

**`yolo26n-pose`**（默认）

```bash
sudo docker run --rm --name rk3572-yolo26-pose \
  --privileged --net=host \
  -e PYTHONUNBUFFERED=1 -e RKNN_LOG_LEVEL=0 \
  ghcr.io/seeed-projects/recomputer-rk-cv/rk3572-yolo26-pose:latest \
  python3 web_detection.py --variant yolo26n-pose \
    --model_path model/yolo26n-pose.rknn --weight_path model/yolo26n-pose.weight --video video/test.mp4
```

**`yolo26s-pose`**

```bash
sudo docker run --rm --name rk3572-yolo26-pose \
  --privileged --net=host \
  -e PYTHONUNBUFFERED=1 -e RKNN_LOG_LEVEL=0 \
  ghcr.io/seeed-projects/recomputer-rk-cv/rk3572-yolo26-pose:latest \
  python3 web_detection.py --variant yolo26s-pose --video video/test.mp4
```

**`yolo26m-pose`**

```bash
sudo docker run --rm --name rk3572-yolo26-pose \
  --privileged --net=host \
  -e PYTHONUNBUFFERED=1 -e RKNN_LOG_LEVEL=0 \
  ghcr.io/seeed-projects/recomputer-rk-cv/rk3572-yolo26-pose:latest \
  python3 web_detection.py --variant yolo26m-pose --video video/test.mp4
```

## 视频输入与结果下载

`--video video/test.mp4` 循环播放内置姿态视频。切换输入时将其替换为下列一项。单独指定 `--variant` 即可自动匹配模型文件。

- `--camera_id -1` 关闭实时预览。进入 **Local Video Analysis → Upload → Analyze → Download**，下载结果 MP4。请在容器退出前下载，或在镜像名前添加 `-v "$(pwd)/workspace:/app/workspace"` 保存文件。
- `--camera_id 0` 使用可用的 `/dev/video0`。Docker 运行时在镜像名前添加 `--device /dev/video0:/dev/video0`。
- `--rtsp 'rtsp://host/path'` 接入可访问的 RTSP 流。

<details><summary>展开 Docker 上传与摄像头一键命令</summary>

**仅离线上传**

```bash
sudo docker run --rm --name rk3572-yolo26-pose \
  --privileged --net=host \
  -e PYTHONUNBUFFERED=1 -e RKNN_LOG_LEVEL=0 \
  ghcr.io/seeed-projects/recomputer-rk-cv/rk3572-yolo26-pose:latest \
  python3 web_detection.py --variant yolo26n-pose --camera_id -1
```

**USB 摄像头**

```bash
sudo docker run --rm --name rk3572-yolo26-pose \
  --privileged --net=host \
  -e PYTHONUNBUFFERED=1 -e RKNN_LOG_LEVEL=0 \
  --device /dev/video0:/dev/video0 \
  ghcr.io/seeed-projects/recomputer-rk-cv/rk3572-yolo26-pose:latest \
  python3 web_detection.py --variant yolo26n-pose --camera_id 0
```

</details>

## API 与排查

在开发板的另一个终端中进入本项目目录执行。

```bash
curl -fsS http://127.0.0.1:8000/api/health
curl -fsS -F file=@model/sample.jpg http://127.0.0.1:8000/api/predict
```

- `NPU_DEVICE_MISSING` 或 `NPU_NOT_FOUND` — 用 `ls -l /dev/rknpu3` 检查设备节点，核对驱动与权限后重跑 `doctor`。`NATIVE_DEVICE_FOUND` 仅表示枚举成功。
- `Address already in use` — 用 `sudo ss -ltnp 'sport = :8000'` 检查占用，停止前一个演示。原生模式也可追加 `--port 8001` 并访问新端口。

参见[模型转换文件](conversion/)和[模型授权说明](NOTICE.md)。
