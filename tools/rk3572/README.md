# RK3572 验证工具

以下命令在仓库根目录执行。主机检查与板端测试分开存档。

## 校验本地交付

```bash
python3 tools/rk3572/check_suite.py --root . --skip-board
python3 tools/rk3572/check_simulator.py --root .
python3 tools/rk3572/check_host_web.py --root .
```

第一条核对模型哈希、分片、项目和构建文件。第二条将模拟器记录与转换回执逐一比对。第三条核对本机 HTTP 记录、源码和 ONNX 哈希。新检出的 QA-CLIP 可直接校验分片，实际原生运行前执行 `python3 src/rk3572_qaclip/scripts/prepare_assets.py` 还原完整权重。

## 复现转换与主机样例

交付目录保留转换脚本、校准图片和参数。完整 ONNX 和训练权重留在转换主机，不随运行项目分发。各项目的 `conversion/README.md` 列出了导出与转换步骤。使用可信来源的权重和独立 Python 环境。

本次使用 Apple Silicon、Python 3.12、SDK 1.1.0 的 RKNN3 Toolkit。该版本 macOS wheel 在常量折叠时读取 `rknn/3rdparty/res/road_300x300.jpg`。若缺少该文件，可从同版 Linux x86_64 wheel 中提取同名图片到转换虚拟环境的对应目录。只需这张图片，保留原平台的执行库和工具链。安装出口模型所需的 Python 包时，以各项目转换说明为准。

若已持有对应 ONNX，设置 `RK3572_ONNX` 指向平铺的文件目录，文件名与各转换回执同名。复现 QA-CLIP 文本编码器时，还要将 `text-calibration.txt` 放到这个目录，保持其引用的中间文件可读。项目移动后重新执行校准准备脚本。

```bash
export RK3572_ONNX="$HOME/rk3572-onnx"
python3 tools/rk3572/simulate.py yolo26
python3 tools/rk3572/compare_samples.py yolo26n
python3 tools/rk3572/host_web_check.py yolo26n
```

- `simulate.py` 用 Toolkit 读取模型文件，按回执对相同 ONNX 和校准输入重建模型、导出并运行模拟器。结果写入各项目 `validation/simulator/`，不写板端 FPS。默认串行，省略项目名时处理所有项目。复现时需使用与回执一致的 ONNX 及应用依赖。
- `compare_samples.py` 用相同输入和 ONNX Runtime CPU 计算参考结果，写入项目的 `validation/reference/`。省略型号时逐一对比所有型号。YOLO 框与模拟器按同类 IoU ≥ 0.5 一对一匹配。两端使用相同预处理和后处理。更换模拟器样例后应同步更新参考结果。
- `host_web_check.py` 用 ONNX Runtime CPU 代替硬件调用，在 127.0.0.1 上验证实际 Web 服务。此命令和样例对照均需 Python 3.11 或更高版本、ONNX、ONNX Runtime 和 `runtime/rk3572/requirements.txt` 中的 Web 及图像依赖。使用 `--all` 执行全部测试。结果写入 `tools/rk3572/.work/host-web/`。
- `prepare_release.py --root .` 在核对已验证的转换回执后重生成 SHA256SUMS 和 QA-CLIP 视觉权重分片。普通验收无须重生成清单。

## RK3572 板端验证

从[运行环境说明](../../runtime/rk3572/README.md)安装 Python 3.11 与 Lite。先跑一个型号，再跑全部。

```bash
sudo -H .venv/bin/python runtime/rk3572/runtime.py doctor
sudo -H .venv/bin/python tools/rk3572/validate_board.py --root . --variants yolo26n
sudo -H .venv/bin/python tools/rk3572/validate_board.py --root .
```

全量测试会自动启动并停止回环地址上的服务，逐型号生成基准、预览图、接口测试与状态记录。板端状态在各项目 `validation/status-*.json`，汇总在 `tools/rk3572/.work/validation-status.json`。若只测一项，可用 `--benchmark-only` 或 `--api-only`。正式验收需重跑完整测试。

将板端每个项目 `validation/` 下的实测 JSON 和 JPEG 同步回代码仓库。确认模型哈希与全套板测一致后，更新中英文说明并复核数据。

```bash
python3 tools/rk3572/check_suite.py --root . --skip-docs
python3 tools/rk3572/make_readmes.py "$PWD"
python3 tools/rk3572/check_suite.py --root .
```

## 单目视频专项复测

YOLO26 Pose 的 `video/test.mp4` 取自 `src/rk3576_yolov8_pose/video/test.mp4`，其他单目项目使用车流视频。更换样片后，请校验对应项目的 `SHA256SUMS`，并用同一视频重新运行该项目所有型号的主机和板端视频测试。验收脚本会分别核对姿态与车流视频的哈希。

暂停其他推理进程，在板端项目根目录依次执行。第一条以 `--camera_id -1` 启动原生服务，检查上传、分析和下载后的 5 帧 MP4。第二条用内置视频在 127.0.0.1 启动临时 RTSP 源，验证握手、推理次数、网页预览帧和快照变化。两项都会自动关闭测试服务。

```bash
sudo -H .venv/bin/python tools/rk3572/verify_offline.py --variants yolo26n
sudo -H .venv/bin/python tools/rk3572/rtsp_loopback.py --variant yolo26n --out tools/rk3572/.work/rtsp
```

上传测试去掉 `--variants yolo26n` 可顺序测试全部单目型号。RTSP 每次选择一个型号。复测结果写入 `tools/rk3572/.work/`，本次实测记录可在[验收文档](../../docs/rk3572/ACCEPTANCE_zh.md)中查看。物理摄像头需单独接入并确认方向、格式、设备编号和帧率。

## 汇总验收记录

将 `.work/offline/` 和 `.work/rtsp/` 中的 JSON、JPEG 分别复制到完整仓库的 `docs/rk3572/offline/`、`docs/rk3572/rtsp/`。更新各型号 README 后，按以下顺序执行。

```bash
python3 tools/rk3572/make_acceptance.py --root .
python3 tools/rk3572/make_acceptance.py --root . --check
```

第一条根据 25 项原生基准、21 项 RTSP 和 21 项独立上传记录生成 Markdown 和 CSV。脚本要求预热 5 帧、计时 30 帧，检查模型哈希、计时样本、预览和视频下载记录。第二条只核对内容，不写文件。更换测试板、测试素材或验收范围后，请同步核实报告中的环境说明和观察结论。
