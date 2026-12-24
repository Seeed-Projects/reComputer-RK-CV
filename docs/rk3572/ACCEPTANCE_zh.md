# RK3572 视觉模型实机验收

**25/25 个型号通过板端基准与 Web 测试，21/21 通过 RTSP 回放，21/21 通过关闭摄像头后的独立上传测试。**

- 测试平台为 reComputer RK3572，ARM64 Linux `6.12.81-vendor-rk35xx`，Python 3.11.14，RKNN3 Lite 1.1.0，使用内置 NPU `/dev/rknpu3` 和 `core_mask=0x1`。测试日期为 2026-12-23、2026-12-24（UTC）。
- 共 10 个项目，25 个运行型号，26 对模型文件。全部以 RK3572 单核 INT8 W8A8 为目标。QA-CLIP 使用文本与视觉两个编码器。
- [下载实测表格](RK3572_FPS.csv) · [模型转换及 ONNX 同帧对照](PRECHECK_zh.md) · [运行环境与常见报错](../../runtime/rk3572/README.md)
- 仅验收原生部署。板上未发现 `/dev/video*`，物理摄像头未测。[镜像构建记录](https://github.com/Seeed-Projects/reComputer-RK-CV/actions/workflows/docker-build-rk3572.yml)单独列出，GHCR 拉取和容器运行不计入本次原生验收。

## 性能与功能

预热 5 帧后计时 30 帧，每次只跑一个型号。推理 FPS 按推理调用的累计时间计算。全流程另计解码、预处理、后处理、绘制和 JPEG 编码。两者都不含网络传输和网页限速。P95 表示第 95 百分位推理耗时，单位为毫秒。部分测试期间后台仍在传输文件。短测结果受系统负载、温度和视频内容影响。

点击项目查看运行命令，点击型号查看原始计时，点击通过状态查看对应的接口记录。

| 项目 | 型号 | 推理 FPS | 全流程 FPS | P95 (ms) | Web | RTSP | 独立上传 | 实机图 |
|---|---|---:|---:|---:|---|---|---|---|
| [MobileNetV2](../../src/rk3572_mobilenetv2/README_zh.md) | [`mobilenetv2-12`](../../src/rk3572_mobilenetv2/validation/benchmark-mobilenetv2-12.json) | 208.57 | 26.39 | 5.00 | [通过](../../src/rk3572_mobilenetv2/validation/api-mobilenetv2-12.json) | [通过](rtsp/mobilenetv2-12-rtsp.json) | [通过](offline/mobilenetv2-12-offline.json) | [末帧](../../src/rk3572_mobilenetv2/validation/benchmark-mobilenetv2-12.jpg) · [网页](../../src/rk3572_mobilenetv2/validation/preview-mobilenetv2-12.jpg) |
| [QA-CLIP ViT-L/14](../../src/rk3572_qaclip/README_zh.md) | [`qaclip-vit-l14`](../../src/rk3572_qaclip/validation/benchmark-qaclip-vit-l14.json) | 5.54 | 4.58 | 181.11 | [通过](../../src/rk3572_qaclip/validation/api-qaclip-vit-l14.json) | [通过](rtsp/qaclip-vit-l14-rtsp.json) | [通过](offline/qaclip-vit-l14-offline.json) | [末帧](../../src/rk3572_qaclip/validation/benchmark-qaclip-vit-l14.jpg) · [网页](../../src/rk3572_qaclip/validation/preview-qaclip-vit-l14.jpg) |
| [RAFT-Stereo](../../src/rk3572_raft_stereo/README_zh.md) | [`raftstereo-eth3d-160x240`](../../src/rk3572_raft_stereo/validation/benchmark-raftstereo-eth3d-160x240.json) | 2.94 | 1.27 | 579.84 | [通过](../../src/rk3572_raft_stereo/validation/api-raftstereo-eth3d-160x240.json) | — | — | [末帧](../../src/rk3572_raft_stereo/validation/benchmark-raftstereo-eth3d-160x240.jpg) · [网页](../../src/rk3572_raft_stereo/validation/preview-raftstereo-eth3d-160x240.jpg) |
| [RAFT-Stereo](../../src/rk3572_raft_stereo/README_zh.md) | [`raftstereo-middlebury-160x240`](../../src/rk3572_raft_stereo/validation/benchmark-raftstereo-middlebury-160x240.json) | 3.11 | 1.31 | 596.38 | [通过](../../src/rk3572_raft_stereo/validation/api-raftstereo-middlebury-160x240.json) | — | — | [末帧](../../src/rk3572_raft_stereo/validation/benchmark-raftstereo-middlebury-160x240.jpg) · [网页](../../src/rk3572_raft_stereo/validation/preview-raftstereo-middlebury-160x240.jpg) |
| [RAFT-Stereo](../../src/rk3572_raft_stereo/README_zh.md) | [`raftstereo-sceneflow-160x240`](../../src/rk3572_raft_stereo/validation/benchmark-raftstereo-sceneflow-160x240.json) | 3.14 | 1.33 | 526.36 | [通过](../../src/rk3572_raft_stereo/validation/api-raftstereo-sceneflow-160x240.json) | — | — | [末帧](../../src/rk3572_raft_stereo/validation/benchmark-raftstereo-sceneflow-160x240.jpg) · [网页](../../src/rk3572_raft_stereo/validation/preview-raftstereo-sceneflow-160x240.jpg) |
| [RAFT-Stereo](../../src/rk3572_raft_stereo/README_zh.md) | [`raftstereo-realtime-160x240`](../../src/rk3572_raft_stereo/validation/benchmark-raftstereo-realtime-160x240.json) | 12.35 | 1.93 | 121.38 | [通过](../../src/rk3572_raft_stereo/validation/api-raftstereo-realtime-160x240.json) | — | — | [末帧](../../src/rk3572_raft_stereo/validation/benchmark-raftstereo-realtime-160x240.jpg) · [网页](../../src/rk3572_raft_stereo/validation/preview-raftstereo-realtime-160x240.jpg) |
| [ResNet50-v2](../../src/rk3572_resnet/README_zh.md) | [`resnet50-v2-7`](../../src/rk3572_resnet/validation/benchmark-resnet50-v2-7.json) | 98.06 | 23.88 | 10.66 | [通过](../../src/rk3572_resnet/validation/api-resnet50-v2-7.json) | [通过](rtsp/resnet50-v2-7-rtsp.json) | [通过](offline/resnet50-v2-7-offline.json) | [末帧](../../src/rk3572_resnet/validation/benchmark-resnet50-v2-7.jpg) · [网页](../../src/rk3572_resnet/validation/preview-resnet50-v2-7.jpg) |
| [YOLO26](../../src/rk3572_yolo26/README_zh.md) | [`yolo26n`](../../src/rk3572_yolo26/validation/benchmark-yolo26n.json) | 48.09 | 12.43 | 23.91 | [通过](../../src/rk3572_yolo26/validation/api-yolo26n.json) | [通过](rtsp/yolo26n-rtsp.json) | [通过](offline/yolo26n-offline.json) | [末帧](../../src/rk3572_yolo26/validation/benchmark-yolo26n.jpg) · [网页](../../src/rk3572_yolo26/validation/preview-yolo26n.jpg) |
| [YOLO26](../../src/rk3572_yolo26/README_zh.md) | [`yolo26s`](../../src/rk3572_yolo26/validation/benchmark-yolo26s.json) | 34.20 | 11.29 | 36.50 | [通过](../../src/rk3572_yolo26/validation/api-yolo26s.json) | [通过](rtsp/yolo26s-rtsp.json) | [通过](offline/yolo26s-offline.json) | [末帧](../../src/rk3572_yolo26/validation/benchmark-yolo26s.jpg) · [网页](../../src/rk3572_yolo26/validation/preview-yolo26s.jpg) |
| [YOLO26](../../src/rk3572_yolo26/README_zh.md) | [`yolo26m`](../../src/rk3572_yolo26/validation/benchmark-yolo26m.json) | 15.44 | 7.97 | 65.20 | [通过](../../src/rk3572_yolo26/validation/api-yolo26m.json) | [通过](rtsp/yolo26m-rtsp.json) | [通过](offline/yolo26m-offline.json) | [末帧](../../src/rk3572_yolo26/validation/benchmark-yolo26m.jpg) · [网页](../../src/rk3572_yolo26/validation/preview-yolo26m.jpg) |
| [YOLO26 Pose](../../src/rk3572_yolo26_pose/README_zh.md) | [`yolo26n-pose`](../../src/rk3572_yolo26_pose/validation/benchmark-yolo26n-pose.json) | 54.74 | 15.52 | 20.22 | [通过](../../src/rk3572_yolo26_pose/validation/api-yolo26n-pose.json) | [通过](rtsp/yolo26n-pose-rtsp.json) | [通过](offline/yolo26n-pose-offline.json) | [末帧](../../src/rk3572_yolo26_pose/validation/benchmark-yolo26n-pose.jpg) · [网页](../../src/rk3572_yolo26_pose/validation/preview-yolo26n-pose.jpg) |
| [YOLO26 Pose](../../src/rk3572_yolo26_pose/README_zh.md) | [`yolo26s-pose`](../../src/rk3572_yolo26_pose/validation/benchmark-yolo26s-pose.json) | 33.50 | 13.23 | 31.69 | [通过](../../src/rk3572_yolo26_pose/validation/api-yolo26s-pose.json) | [通过](rtsp/yolo26s-pose-rtsp.json) | [通过](offline/yolo26s-pose-offline.json) | [末帧](../../src/rk3572_yolo26_pose/validation/benchmark-yolo26s-pose.jpg) · [网页](../../src/rk3572_yolo26_pose/validation/preview-yolo26s-pose.jpg) |
| [YOLO26 Pose](../../src/rk3572_yolo26_pose/README_zh.md) | [`yolo26m-pose`](../../src/rk3572_yolo26_pose/validation/benchmark-yolo26m-pose.json) | 14.90 | 8.59 | 69.14 | [通过](../../src/rk3572_yolo26_pose/validation/api-yolo26m-pose.json) | [通过](rtsp/yolo26m-pose-rtsp.json) | [通过](offline/yolo26m-pose-offline.json) | [末帧](../../src/rk3572_yolo26_pose/validation/benchmark-yolo26m-pose.jpg) · [网页](../../src/rk3572_yolo26_pose/validation/preview-yolo26m-pose.jpg) |
| [YOLO26 Segment](../../src/rk3572_yolo26_segment/README_zh.md) | [`yolo26n-seg`](../../src/rk3572_yolo26_segment/validation/benchmark-yolo26n-seg.json) | 28.35 | 3.38 | 42.21 | [通过](../../src/rk3572_yolo26_segment/validation/api-yolo26n-seg.json) | [通过](rtsp/yolo26n-seg-rtsp.json) | [通过](offline/yolo26n-seg-offline.json) | [末帧](../../src/rk3572_yolo26_segment/validation/benchmark-yolo26n-seg.jpg) · [网页](../../src/rk3572_yolo26_segment/validation/preview-yolo26n-seg.jpg) |
| [YOLO26 Segment](../../src/rk3572_yolo26_segment/README_zh.md) | [`yolo26s-seg`](../../src/rk3572_yolo26_segment/validation/benchmark-yolo26s-seg.json) | 17.98 | 2.22 | 63.71 | [通过](../../src/rk3572_yolo26_segment/validation/api-yolo26s-seg.json) | [通过](rtsp/yolo26s-seg-rtsp.json) | [通过](offline/yolo26s-seg-offline.json) | [末帧](../../src/rk3572_yolo26_segment/validation/benchmark-yolo26s-seg.jpg) · [网页](../../src/rk3572_yolo26_segment/validation/preview-yolo26s-seg.jpg) |
| [YOLO26 Segment](../../src/rk3572_yolo26_segment/README_zh.md) | [`yolo26m-seg`](../../src/rk3572_yolo26_segment/validation/benchmark-yolo26m-seg.json) | 8.46 | 1.92 | 122.04 | [通过](../../src/rk3572_yolo26_segment/validation/api-yolo26m-seg.json) | [通过](rtsp/yolo26m-seg-rtsp.json) | [通过](offline/yolo26m-seg-offline.json) | [末帧](../../src/rk3572_yolo26_segment/validation/benchmark-yolo26m-seg.jpg) · [网页](../../src/rk3572_yolo26_segment/validation/preview-yolo26m-seg.jpg) |
| [YOLOv5](../../src/rk3572_yolov5/README_zh.md) | [`yolov5n`](../../src/rk3572_yolov5/validation/benchmark-yolov5n.json) | 31.60 | 9.73 | 39.54 | [通过](../../src/rk3572_yolov5/validation/api-yolov5n.json) | [通过](rtsp/yolov5n-rtsp.json) | [通过](offline/yolov5n-offline.json) | [末帧](../../src/rk3572_yolov5/validation/benchmark-yolov5n.jpg) · [网页](../../src/rk3572_yolov5/validation/preview-yolov5n.jpg) |
| [YOLOv5](../../src/rk3572_yolov5/README_zh.md) | [`yolov5s`](../../src/rk3572_yolov5/validation/benchmark-yolov5s.json) | 25.58 | 9.12 | 41.96 | [通过](../../src/rk3572_yolov5/validation/api-yolov5s.json) | [通过](rtsp/yolov5s-rtsp.json) | [通过](offline/yolov5s-offline.json) | [末帧](../../src/rk3572_yolov5/validation/benchmark-yolov5s.jpg) · [网页](../../src/rk3572_yolov5/validation/preview-yolov5s.jpg) |
| [YOLOv5](../../src/rk3572_yolov5/README_zh.md) | [`yolov5m`](../../src/rk3572_yolov5/validation/benchmark-yolov5m.json) | 15.67 | 7.31 | 71.60 | [通过](../../src/rk3572_yolov5/validation/api-yolov5m.json) | [通过](rtsp/yolov5m-rtsp.json) | [通过](offline/yolov5m-offline.json) | [末帧](../../src/rk3572_yolov5/validation/benchmark-yolov5m.jpg) · [网页](../../src/rk3572_yolov5/validation/preview-yolov5m.jpg) |
| [YOLOv6](../../src/rk3572_yolov6/README_zh.md) | [`yolov6n`](../../src/rk3572_yolov6/validation/benchmark-yolov6n.json) | 62.36 | 14.86 | 17.04 | [通过](../../src/rk3572_yolov6/validation/api-yolov6n.json) | [通过](rtsp/yolov6n-rtsp.json) | [通过](offline/yolov6n-offline.json) | [末帧](../../src/rk3572_yolov6/validation/benchmark-yolov6n.jpg) · [网页](../../src/rk3572_yolov6/validation/preview-yolov6n.jpg) |
| [YOLOv6](../../src/rk3572_yolov6/README_zh.md) | [`yolov6s`](../../src/rk3572_yolov6/validation/benchmark-yolov6s.json) | 27.37 | 11.32 | 38.75 | [通过](../../src/rk3572_yolov6/validation/api-yolov6s.json) | [通过](rtsp/yolov6s-rtsp.json) | [通过](offline/yolov6s-offline.json) | [末帧](../../src/rk3572_yolov6/validation/benchmark-yolov6s.jpg) · [网页](../../src/rk3572_yolov6/validation/preview-yolov6s.jpg) |
| [YOLOv6](../../src/rk3572_yolov6/README_zh.md) | [`yolov6m`](../../src/rk3572_yolov6/validation/benchmark-yolov6m.json) | 15.59 | 7.57 | 74.15 | [通过](../../src/rk3572_yolov6/validation/api-yolov6m.json) | [通过](rtsp/yolov6m-rtsp.json) | [通过](offline/yolov6m-offline.json) | [末帧](../../src/rk3572_yolov6/validation/benchmark-yolov6m.jpg) · [网页](../../src/rk3572_yolov6/validation/preview-yolov6m.jpg) |
| [YOLOv8](../../src/rk3572_yolov8/README_zh.md) | [`yolov8n`](../../src/rk3572_yolov8/validation/benchmark-yolov8n.json) | 42.73 | 11.40 | 28.31 | [通过](../../src/rk3572_yolov8/validation/api-yolov8n.json) | [通过](rtsp/yolov8n-rtsp.json) | [通过](offline/yolov8n-offline.json) | [末帧](../../src/rk3572_yolov8/validation/benchmark-yolov8n.jpg) · [网页](../../src/rk3572_yolov8/validation/preview-yolov8n.jpg) |
| [YOLOv8](../../src/rk3572_yolov8/README_zh.md) | [`yolov8s`](../../src/rk3572_yolov8/validation/benchmark-yolov8s.json) | 30.29 | 10.17 | 34.75 | [通过](../../src/rk3572_yolov8/validation/api-yolov8s.json) | [通过](rtsp/yolov8s-rtsp.json) | [通过](offline/yolov8s-offline.json) | [末帧](../../src/rk3572_yolov8/validation/benchmark-yolov8s.jpg) · [网页](../../src/rk3572_yolov8/validation/preview-yolov8s.jpg) |
| [YOLOv8](../../src/rk3572_yolov8/README_zh.md) | [`yolov8m`](../../src/rk3572_yolov8/validation/benchmark-yolov8m.json) | 14.93 | 7.62 | 69.32 | [通过](../../src/rk3572_yolov8/validation/api-yolov8m.json) | [通过](rtsp/yolov8m-rtsp.json) | [通过](offline/yolov8m-offline.json) | [末帧](../../src/rk3572_yolov8/validation/benchmark-yolov8m.jpg) · [网页](../../src/rk3572_yolov8/validation/preview-yolov8m.jpg) |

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
