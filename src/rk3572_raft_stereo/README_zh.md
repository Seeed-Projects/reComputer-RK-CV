# RAFT-Stereo · RK3572

[English](README.md) | 中文

从左右目图像估计视差，固定迭代 1 次。换算实际距离需要相机标定的焦距与基线。

默认型号 `raftstereo-eth3d-160x240` · RGB 2 × 240 × 160 · INT8 W8A8 · RKNN3 Lite 1.1.0 · `core_mask=0x1`

**RK3572 实机网页快照** · [raftstereo-eth3d-160x240](validation/preview-raftstereo-eth3d-160x240.jpg) · [raftstereo-middlebury-160x240](validation/preview-raftstereo-middlebury-160x240.jpg) · [raftstereo-sceneflow-160x240](validation/preview-raftstereo-sceneflow-160x240.jpg) · [raftstereo-realtime-160x240](validation/preview-raftstereo-realtime-160x240.jpg)

**RKNN3 Toolkit 模拟器预览** · [raftstereo-eth3d-160x240](validation/simulator/raftstereo-eth3d-160x240.jpg) · [raftstereo-middlebury-160x240](validation/simulator/raftstereo-middlebury-160x240.jpg) · [raftstereo-sceneflow-160x240](validation/simulator/raftstereo-sceneflow-160x240.jpg) · [raftstereo-realtime-160x240](validation/simulator/raftstereo-realtime-160x240.jpg)

## 板端原生运行

需要 RK3572 的 ARM64 Linux、原厂驱动及 `/dev/rknpu3`。从仓库根目录执行，使用已配好的 Python 3.11 环境 `.venv`。首次安装可参考[运行时说明](../../runtime/rk3572/README.md)。

```bash
cd src/rk3572_raft_stereo
sudo -H ../../.venv/bin/python ../../runtime/rk3572/runtime.py doctor
sudo -H ../../.venv/bin/python ../../runtime/rk3572/runtime.py python3 web_detection.py --variant raftstereo-eth3d-160x240
```

访问 `http://<开发板IP>:8000`，接口文档在 `/docs`。切换型号或跑基准前按 **Ctrl+C** 停止当前演示。

## RK3572 原生实测

| 型号 | 原生验收 | 预热 + 计时 | 推理 FPS | 全流程 FPS | 推理 P95 (ms) |
|---|---|---:|---:|---:|---:|
| `raftstereo-eth3d-160x240` | 基准和 Web 通过 | 5 + 30 | 2.94 | 1.27 | 579.84 |
| `raftstereo-middlebury-160x240` | 基准和 Web 通过 | 5 + 30 | 3.11 | 1.31 | 596.38 |
| `raftstereo-sceneflow-160x240` | 基准和 Web 通过 | 5 + 30 | 3.14 | 1.33 | 526.36 |
| `raftstereo-realtime-160x240` | 基准和 Web 通过 | 5 + 30 | 12.35 | 1.93 | 121.38 |

重复使用 `model/xt_left.jpg` 和 `model/xt_right.jpg`，FPS 按每秒图像对数计算。全流程包含解码、预处理、推理、后处理、绘制和 JPEG 编码，跳过网络传输及预览限速。

查看[验收记录](../../docs/rk3572/ACCEPTANCE_zh.md)和[全部实测数据](../../docs/rk3572/RK3572_FPS.csv)。在同一项目目录复测，结果写入 `workspace/`。

```bash
sudo -H ../../.venv/bin/python ../../runtime/rk3572/runtime.py python3 benchmark.py \
  --variant raftstereo-eth3d-160x240 --warmup 5 --frames 30 --output workspace/benchmark-raftstereo-eth3d-160x240.json
```

## Docker 快速部署

> [RK3572 工作流](https://github.com/Seeed-Projects/reComputer-RK-CV/actions/workflows/docker-build-rk3572.yml) 在 `main` 分支构建成功后更新 ARM64 镜像的 `latest` 标签。

#### 步骤 A · 拉取镜像

```bash
sudo docker pull ghcr.io/seeed-projects/recomputer-rk-cv/rk3572-raft-stereo:latest
```

#### 步骤 B · 一键运行

每次只运行一条。`--net=host` 使用开发板的 8000 端口。`--privileged` 授予容器广泛的主机设备访问权限，请使用可信镜像和网络。

**`raftstereo-eth3d-160x240`**（默认）

```bash
sudo docker run --rm --name rk3572-raft-stereo \
  --privileged --net=host \
  -e PYTHONUNBUFFERED=1 -e RKNN_LOG_LEVEL=0 \
  ghcr.io/seeed-projects/recomputer-rk-cv/rk3572-raft-stereo:latest \
  python3 web_detection.py --variant raftstereo-eth3d-160x240
```

**`raftstereo-middlebury-160x240`**

```bash
sudo docker run --rm --name rk3572-raft-stereo \
  --privileged --net=host \
  -e PYTHONUNBUFFERED=1 -e RKNN_LOG_LEVEL=0 \
  ghcr.io/seeed-projects/recomputer-rk-cv/rk3572-raft-stereo:latest \
  python3 web_detection.py --variant raftstereo-middlebury-160x240
```

**`raftstereo-sceneflow-160x240`**

```bash
sudo docker run --rm --name rk3572-raft-stereo \
  --privileged --net=host \
  -e PYTHONUNBUFFERED=1 -e RKNN_LOG_LEVEL=0 \
  ghcr.io/seeed-projects/recomputer-rk-cv/rk3572-raft-stereo:latest \
  python3 web_detection.py --variant raftstereo-sceneflow-160x240
```

**`raftstereo-realtime-160x240`**

```bash
sudo docker run --rm --name rk3572-raft-stereo \
  --privileged --net=host \
  -e PYTHONUNBUFFERED=1 -e RKNN_LOG_LEVEL=0 \
  ghcr.io/seeed-projects/recomputer-rk-cv/rk3572-raft-stereo:latest \
  python3 web_detection.py --variant raftstereo-realtime-160x240
```

## 双目输入

页面默认预览样例图像对。分别在 **Left image** 与 **Right image** 选择同步、已校正且同尺寸的图像，点击 **Estimate disparity**。当前仅支持成对图片，暂不支持视频或实时摄像头。

## API 与排查

在开发板的另一个终端中进入本项目目录执行。

```bash
curl -fsS http://127.0.0.1:8000/api/health
curl -fsS http://127.0.0.1:8000/api/sample -o disparity.jpg
curl -fsS -F left=@model/xt_left.jpg -F right=@model/xt_right.jpg http://127.0.0.1:8000/api/predict
```

- `NPU_DEVICE_MISSING` 或 `NPU_NOT_FOUND` — 用 `ls -l /dev/rknpu3` 检查设备节点，核对驱动与权限后重跑 `doctor`。`NATIVE_DEVICE_FOUND` 仅表示枚举成功。
- `Address already in use` — 用 `sudo ss -ltnp 'sport = :8000'` 检查占用，停止前一个演示。原生模式也可追加 `--port 8001` 并访问新端口。

参见[模型转换文件](conversion/)和[模型授权说明](NOTICE.md)。
