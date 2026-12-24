# YOLO26 Pose · RK3572

English | [中文](README_zh.md)

Estimate 17 body keypoints per person and draw each skeleton on the bundled pose video.

Default `yolo26n-pose` · RGB 640 × 640 · INT8 W8A8 · RKNN3 Lite 1.1.0 · `core_mask=0x1`

**RK3572 Web snapshots** · [yolo26n-pose](validation/preview-yolo26n-pose.jpg) · [yolo26s-pose](validation/preview-yolo26s-pose.jpg) · [yolo26m-pose](validation/preview-yolo26m-pose.jpg)

**RKNN3 Toolkit simulator previews** · [yolo26n-pose](validation/simulator/yolo26n-pose.jpg) · [yolo26s-pose](validation/simulator/yolo26s-pose.jpg) · [yolo26m-pose](validation/simulator/yolo26m-pose.jpg)

## Run on the board

Use ARM64 Linux on RK3572 with the vendor driver and `/dev/rknpu3`. From the repository root, use the prepared Python 3.11 environment in `.venv`. For a fresh setup, see the [runtime guide](../../runtime/rk3572/README.md) for the Python setup.

```bash
cd src/rk3572_yolo26_pose
sudo -H ../../.venv/bin/python ../../runtime/rk3572/runtime.py doctor
sudo -H ../../.venv/bin/python ../../runtime/rk3572/runtime.py python3 web_detection.py --variant yolo26n-pose --video video/test.mp4
```

Open `http://<board-IP>:8000`. API docs are at `/docs`. Stop the current demo with **Ctrl+C** before switching variants or running a benchmark.

## Native RK3572 benchmarks

| Variant | Native checks | Warmup + timed | Runtime FPS | Pipeline FPS | Runtime P95 (ms) |
|---|---|---:|---:|---:|---:|
| `yolo26n-pose` | Benchmark + Web passed | 5 + 30 | 54.74 | 15.52 | 20.22 |
| `yolo26s-pose` | Benchmark + Web passed | 5 + 30 | 33.50 | 13.23 | 31.69 |
| `yolo26m-pose` | Benchmark + Web passed | 5 + 30 | 14.90 | 8.59 | 69.14 |

Benchmarks use the pose clip from `src/rk3576_yolov8_pose/video/test.mp4`. Runtime FPS measures synchronous RKNN3 inference. The pipeline includes decoding, preprocessing, inference, postprocessing, rendering and JPEG encoding. HTTP and preview pacing are excluded.

See the [test report](../../docs/rk3572/ACCEPTANCE_zh.md) and [all measurements](../../docs/rk3572/RK3572_FPS.csv). Repeat from this project directory. The result goes to `workspace/`.

```bash
sudo -H ../../.venv/bin/python ../../runtime/rk3572/runtime.py python3 benchmark.py \
  --variant yolo26n-pose --warmup 5 --frames 30 --output workspace/benchmark-yolo26n-pose.json
```

## Docker quick start

> The [RK3572 workflow](https://github.com/Seeed-Projects/reComputer-RK-CV/actions/workflows/docker-build-rk3572.yml) publishes the ARM64 image with the `latest` tag on successful builds from `main`.

#### Step A · Pull the image

```bash
sudo docker pull ghcr.io/seeed-projects/recomputer-rk-cv/rk3572-yolo26-pose:latest
```

#### Step B · One-command run

Run one command at a time. `--net=host` serves the UI on port 8000. `--privileged` grants broad host device access. Use a trusted image on a trusted network.

**`yolo26n-pose`** (default)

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

## Video sources and downloads

`--video video/test.mp4` loops the bundled pose clip. Replace this argument with one option below. `--variant` automatically selects the matching model files.

- `--camera_id -1` opens the upload UI without live preview. Choose **Local Video Analysis → Upload → Analyze → Download** to save the result MP4. Download before the container exits, or add `-v "$(pwd)/workspace:/app/workspace"` before the image name to persist files.
- `--camera_id 0` selects an available camera at `/dev/video0`. In Docker, insert `--device /dev/video0:/dev/video0` before the image name.
- `--rtsp 'rtsp://host/path'` opens a reachable stream.

<details><summary>Copy Docker commands for uploads and cameras</summary>

**Upload only**

```bash
sudo docker run --rm --name rk3572-yolo26-pose \
  --privileged --net=host \
  -e PYTHONUNBUFFERED=1 -e RKNN_LOG_LEVEL=0 \
  ghcr.io/seeed-projects/recomputer-rk-cv/rk3572-yolo26-pose:latest \
  python3 web_detection.py --variant yolo26n-pose --camera_id -1
```

**USB camera**

```bash
sudo docker run --rm --name rk3572-yolo26-pose \
  --privileged --net=host \
  -e PYTHONUNBUFFERED=1 -e RKNN_LOG_LEVEL=0 \
  --device /dev/video0:/dev/video0 \
  ghcr.io/seeed-projects/recomputer-rk-cv/rk3572-yolo26-pose:latest \
  python3 web_detection.py --variant yolo26n-pose --camera_id 0
```

</details>

## API and troubleshooting

Run these checks in a second board terminal, from this project directory.

```bash
curl -fsS http://127.0.0.1:8000/api/health
curl -fsS -F file=@model/sample.jpg http://127.0.0.1:8000/api/predict
```

- `NPU_DEVICE_MISSING` or `NPU_NOT_FOUND` — check `ls -l /dev/rknpu3`, the board driver and device access. Run `doctor` again. `NATIVE_DEVICE_FOUND` confirms enumeration only.
- `Address already in use` — check `sudo ss -ltnp 'sport = :8000'`. Stop the previous demo. Native mode also accepts `--port 8001`.

See [conversion files](conversion/) and [model notices](NOTICE.md).
