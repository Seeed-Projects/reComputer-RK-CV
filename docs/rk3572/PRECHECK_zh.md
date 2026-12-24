# RK3572 模型转换与同帧对照

此处记录 Mac 上的转换、模拟器与 ONNX 对照。RK3572 硬件推理、网页测试和复测命令见[实机验收报告](ACCEPTANCE_zh.md)。

| 检查 | 结果 |
|---|---|
| 项目与模型 | 10 个独立项目，25 个运行型号，26/26 对 `.rknn` 与 `.weight` |
| 转换配置 | RKNN3 Toolkit 1.1.0，目标 `rk3572`，单核，W8A8，normal/channel |
| RKNN3 模拟器 | 25/25 个型号通过样例检查，独立重建与交付模型逐文件比对 SHA256 |
| Web 接口 | 25/25 个型号通过本机 ONNX Runtime CPU 回归，共 46 项，详见[接口记录](host-web/summary.json) |

## 逐项检查

点击项目进入中文说明，点击样例结果查看模拟器输出。SDK 能读取已导出的模型。模拟器需从对应 ONNX 和校准数据重新构建后推理，结果保存在各项目的 `validation/simulator/`。Web 测试在本机通过 HTTP 调用项目服务，后端替换为 ONNX Runtime CPU。

| 项目 | 型号 | 模型对数 | 模拟器样例 | ONNX 同输入对照 | Web |
|---|---|---:|---|---|---|
| [YOLO26](../../src/rk3572_yolo26/README_zh.md) | `yolo26n` | 1 | [bus、person，共 5 个框](../../src/rk3572_yolo26/validation/simulator/yolo26n.jpg) | [5/5 匹配](../../src/rk3572_yolo26/validation/reference/yolo26n.jpg) | 通过 |
| [YOLO26](../../src/rk3572_yolo26/README_zh.md) | `yolo26s` | 1 | [bus、person，共 5 个框](../../src/rk3572_yolo26/validation/simulator/yolo26s.jpg) | [5/5 匹配](../../src/rk3572_yolo26/validation/reference/yolo26s.jpg) | 通过 |
| [YOLO26](../../src/rk3572_yolo26/README_zh.md) | `yolo26m` | 1 | [bus、person，共 5 个框](../../src/rk3572_yolo26/validation/simulator/yolo26m.jpg) | [5/5 匹配](../../src/rk3572_yolo26/validation/reference/yolo26m.jpg) | 通过 |
| [YOLO26 Segment](../../src/rk3572_yolo26_segment/README_zh.md) | `yolo26n-seg` | 1 | [4 个带轮廓的实例](../../src/rk3572_yolo26_segment/validation/simulator/yolo26n-seg.jpg) | [4/4 匹配](../../src/rk3572_yolo26_segment/validation/reference/yolo26n-seg.jpg) | 通过 |
| [YOLO26 Segment](../../src/rk3572_yolo26_segment/README_zh.md) | `yolo26s-seg` | 1 | [5 个带轮廓的实例](../../src/rk3572_yolo26_segment/validation/simulator/yolo26s-seg.jpg) | [4/4 匹配，另有 1 框](../../src/rk3572_yolo26_segment/validation/reference/yolo26s-seg.jpg) | 通过 |
| [YOLO26 Segment](../../src/rk3572_yolo26_segment/README_zh.md) | `yolo26m-seg` | 1 | [5 个带轮廓的实例](../../src/rk3572_yolo26_segment/validation/simulator/yolo26m-seg.jpg) | [5/5 匹配](../../src/rk3572_yolo26_segment/validation/reference/yolo26m-seg.jpg) | 通过 |
| [YOLO26 Pose](../../src/rk3572_yolo26_pose/README_zh.md) | `yolo26n-pose` | 1 | [4 人，每人 17 个关键点](../../src/rk3572_yolo26_pose/validation/simulator/yolo26n-pose.jpg) | [4/4 匹配](../../src/rk3572_yolo26_pose/validation/reference/yolo26n-pose.jpg) | 通过 |
| [YOLO26 Pose](../../src/rk3572_yolo26_pose/README_zh.md) | `yolo26s-pose` | 1 | [4 人，每人 17 个关键点](../../src/rk3572_yolo26_pose/validation/simulator/yolo26s-pose.jpg) | [4/4 匹配](../../src/rk3572_yolo26_pose/validation/reference/yolo26s-pose.jpg) | 通过 |
| [YOLO26 Pose](../../src/rk3572_yolo26_pose/README_zh.md) | `yolo26m-pose` | 1 | [4 人，每人 17 个关键点](../../src/rk3572_yolo26_pose/validation/simulator/yolo26m-pose.jpg) | [3/3 匹配，另有 1 框](../../src/rk3572_yolo26_pose/validation/reference/yolo26m-pose.jpg) | 通过 |
| [YOLOv5](../../src/rk3572_yolov5/README_zh.md) | `yolov5n` | 1 | [bus、person，共 4 个框](../../src/rk3572_yolov5/validation/simulator/yolov5n.jpg) | [4/4 匹配](../../src/rk3572_yolov5/validation/reference/yolov5n.jpg) | 通过 |
| [YOLOv5](../../src/rk3572_yolov5/README_zh.md) | `yolov5s` | 1 | [bus、person，共 5 个框](../../src/rk3572_yolov5/validation/simulator/yolov5s.jpg) | [5/5 匹配](../../src/rk3572_yolov5/validation/reference/yolov5s.jpg) | 通过 |
| [YOLOv5](../../src/rk3572_yolov5/README_zh.md) | `yolov5m` | 1 | [bus、person，共 5 个框](../../src/rk3572_yolov5/validation/simulator/yolov5m.jpg) | [5/5 匹配](../../src/rk3572_yolov5/validation/reference/yolov5m.jpg) | 通过 |
| [YOLOv6](../../src/rk3572_yolov6/README_zh.md) | `yolov6n` | 1 | [bus、person、stop sign，共 7 个框](../../src/rk3572_yolov6/validation/simulator/yolov6n.jpg) | [7/7 匹配](../../src/rk3572_yolov6/validation/reference/yolov6n.jpg) | 通过 |
| [YOLOv6](../../src/rk3572_yolov6/README_zh.md) | `yolov6s` | 1 | [bus、person、stop sign、tie，共 7 个框](../../src/rk3572_yolov6/validation/simulator/yolov6s.jpg) | [7/7 匹配](../../src/rk3572_yolov6/validation/reference/yolov6s.jpg) | 通过 |
| [YOLOv6](../../src/rk3572_yolov6/README_zh.md) | `yolov6m` | 1 | [bus、person、tie，共 6 个框](../../src/rk3572_yolov6/validation/simulator/yolov6m.jpg) | [6/6 匹配](../../src/rk3572_yolov6/validation/reference/yolov6m.jpg) | 通过 |
| [YOLOv8](../../src/rk3572_yolov8/README_zh.md) | `yolov8n` | 1 | [bus、person，共 5 个框](../../src/rk3572_yolov8/validation/simulator/yolov8n.jpg) | [5/5 匹配](../../src/rk3572_yolov8/validation/reference/yolov8n.jpg) | 通过 |
| [YOLOv8](../../src/rk3572_yolov8/README_zh.md) | `yolov8s` | 1 | [bus、person，共 5 个框](../../src/rk3572_yolov8/validation/simulator/yolov8s.jpg) | [5/5 匹配](../../src/rk3572_yolov8/validation/reference/yolov8s.jpg) | 通过 |
| [YOLOv8](../../src/rk3572_yolov8/README_zh.md) | `yolov8m` | 1 | [bus、person，共 5 个框](../../src/rk3572_yolov8/validation/simulator/yolov8m.jpg) | [5/5 匹配](../../src/rk3572_yolov8/validation/reference/yolov8m.jpg) | 通过 |
| [MobileNetV2](../../src/rk3572_mobilenetv2/README_zh.md) | `mobilenetv2-12` | 1 | [Top 1 chime](../../src/rk3572_mobilenetv2/validation/simulator/mobilenetv2-12.jpg) | [首选一致](../../src/rk3572_mobilenetv2/validation/reference/mobilenetv2-12.jpg) | 通过 |
| [ResNet50-v2](../../src/rk3572_resnet/README_zh.md) | `resnet50-v2-7` | 1 | [Top 1 Shih-Tzu](../../src/rk3572_resnet/validation/simulator/resnet50-v2-7.jpg) | [首选一致](../../src/rk3572_resnet/validation/reference/resnet50-v2-7.jpg) | 通过 |
| [RAFT-Stereo](../../src/rk3572_raft_stereo/README_zh.md) | `raftstereo-eth3d-160x240` | 1 | [有符号视差 -84.93 至 11.26](../../src/rk3572_raft_stereo/validation/simulator/raftstereo-eth3d-160x240.jpg) | [查看浮点图](../../src/rk3572_raft_stereo/validation/reference/raftstereo-eth3d-160x240.jpg) | 通过 |
| [RAFT-Stereo](../../src/rk3572_raft_stereo/README_zh.md) | `raftstereo-middlebury-160x240` | 1 | [有符号视差 -143.93 至 0.00](../../src/rk3572_raft_stereo/validation/simulator/raftstereo-middlebury-160x240.jpg) | [查看浮点图](../../src/rk3572_raft_stereo/validation/reference/raftstereo-middlebury-160x240.jpg) | 通过 |
| [RAFT-Stereo](../../src/rk3572_raft_stereo/README_zh.md) | `raftstereo-sceneflow-160x240` | 1 | [有符号视差 -92.49 至 12.89](../../src/rk3572_raft_stereo/validation/simulator/raftstereo-sceneflow-160x240.jpg) | [查看浮点图](../../src/rk3572_raft_stereo/validation/reference/raftstereo-sceneflow-160x240.jpg) | 通过 |
| [RAFT-Stereo](../../src/rk3572_raft_stereo/README_zh.md) | `raftstereo-realtime-160x240` | 1 | [有符号视差 -35.33 至 0.28](../../src/rk3572_raft_stereo/validation/simulator/raftstereo-realtime-160x240.jpg) | [查看浮点图](../../src/rk3572_raft_stereo/validation/reference/raftstereo-realtime-160x240.jpg) | 通过 |
| [QA-CLIP ViT-L/14](../../src/rk3572_qaclip/README_zh.md) | `qaclip-vit-l14` | 2 | [首选「一条公路」，共 8 个提示词](../../src/rk3572_qaclip/validation/simulator/qaclip-vit-l14.jpg) | [首选一致](../../src/rk3572_qaclip/validation/reference/qaclip-vit-l14.jpg) | 通过 |

## 如何判断结果

- 检测样例需包含人和公交车。分割检查实例多边形，姿态检查每人 17 个关键点。分类检查样例预期类别是否进入前五。
- 18 个 YOLO 型号按同类别、框交并比 IoU ≥ 0.5、重叠度从高到低一对一匹配。ONNX 的 88 个框均匹配。INT8 共 90 个框，`yolo26s-seg` 和 `yolo26m-pose` 各多出一个行人框。对照只比较框，未评估分割面积和关键点误差。ONNX 输出也可能有误检。
- 9 个单目项目使用 `video/test.mp4`。YOLO26 Pose 复用 RK3576 YOLOv8 Pose 的人物视频，其余 8 个项目使用车流视频。逐个型号检查视频预览、`--camera_id -1`、视频上传、分析以及下载后的 5 帧解码。
- RAFT-Stereo 使用等尺寸左右目图像，160 × 240、单次迭代。输出为有符号视差。换算米制距离还需要相机标定参数。
- QA-CLIP 使用同一组中文提示词比较画面与文字的相似度。车流首帧均首选「一条公路」，归一化得分由 ONNX 的 49.1% 变为 INT8 的 34.5%，第二名由「一辆汽车」变为「一栋房子」。QA-CLIP 的两个编码器计为一个运行型号。
- YOLOv6 的样图包含低置信度候选框，可能出现交通标志、领带等误检。请按现场数据调整置信度。
- Mac 模拟器和数值库曾报告矩阵乘法警告。对 YOLO26 分割的 331 个掩膜做了[独立双精度复核](host-web/segmentation-numerics.json)，二值化结果没有差异。QA-CLIP 的 8 个候选得分均为有限值，归一化校验通过。
- W8A8 为量化配置。输入、中间张量和部分计算可保留浮点。单张样例用于验证流程，不代表完整数据集精度。

## 本地复核

Mac 上已将交付包解压到临时目录并安装到独立 Git 工作树。校验了全部项目的校验和、QA-CLIP 权重还原、原有根文档保留和重复安装。同名项目文件冲突时会在写入前停止。

在项目树根目录执行。首次进入时，QA-CLIP 视觉权重可以从分片还原。

```bash
python3 src/rk3572_qaclip/scripts/prepare_assets.py
python3 tools/rk3572/check_suite.py --root . --skip-board
python3 tools/rk3572/check_simulator.py --root .
python3 tools/rk3572/check_host_web.py --root .
python3 -B -m unittest discover -s runtime/rk3572 -p test_runtime.py
```
