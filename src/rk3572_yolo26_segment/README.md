# YOLO26 Segment · RK3572

English | [中文](README_zh.md)

Segment individual objects in 80 COCO classes. The preview overlays masks and the API returns polygons.

Default `yolo26n-seg` · RGB 640 × 640 · INT8 W8A8 · RKNN3 Lite 1.1.0 · `core_mask=0x1`

**RK3572 Web snapshots** · [yolo26n-seg](validation/preview-yolo26n-seg.jpg) · [yolo26s-seg](validation/preview-yolo26s-seg.jpg) · [yolo26m-seg](validation/preview-yolo26m-seg.jpg)

**RKNN3 Toolkit simulator previews** · [yolo26n-seg](validation/simulator/yolo26n-seg.jpg) · [yolo26s-seg](validation/simulator/yolo26s-seg.jpg) · [yolo26m-seg](validation/simulator/yolo26m-seg.jpg)

## Run on the board

Use ARM64 Linux on RK3572 with the vendor driver and `/dev/rknpu3`. From the repository root, use the prepared Python 3.11 environment in `.venv`. For a fresh setup, see the [runtime guide](../../runtime/rk3572/README.md) for the Python setup.

```bash
cd src/rk3572_yolo26_segment
sudo -H ../../.venv/bin/python ../../runtime/rk3572/runtime.py doctor
sudo -H ../../.venv/bin/python ../../runtime/rk3572/runtime.py python3 web_detection.py --variant yolo26n-seg --video video/test.mp4
```

Open `http://<board-IP>:8000`. API docs are at `/docs`. Stop the current demo with **Ctrl+C** before switching variants or running a benchmark.

## Native RK3572 benchmarks

| Variant | Native checks | Warmup + timed | Runtime FPS | Pipeline FPS | Runtime P95 (ms) |
|---|---|---:|---:|---:|---:|
| `yolo26n-seg` | Benchmark + Web passed | 5 + 30 | 28.35 | 3.38 | 42.21 |
| `yolo26s-seg` | Benchmark + Web passed | 5 + 30 | 17.98 | 2.22 | 63.71 |
| `yolo26m-seg` | Benchmark + Web passed | 5 + 30 | 8.46 | 1.92 | 122.04 |

Runtime FPS measures synchronous RKNN3 inference. The pipeline includes decoding, preprocessing, inference, postprocessing, rendering and JPEG encoding. HTTP and preview pacing are excluded.

See the [test report](../../docs/rk3572/ACCEPTANCE_zh.md) and [all measurements](../../docs/rk3572/RK3572_FPS.csv). Repeat from this project directory. The result goes to `workspace/`.

```bash
sudo -H ../../.venv/bin/python ../../runtime/rk3572/runtime.py python3 benchmark.py \
  --variant yolo26n-seg --warmup 5 --frames 30 --output workspace/benchmark-yolo26n-seg.json
```

## Docker quick start

> The [RK3572 workflow](https://github.com/Seeed-Projects/reComputer-RK-CV/actions/workflows/docker-build-rk3572.yml) publishes the ARM64 image with the `latest` tag on successful builds from `main`.

#### Step A · Pull the image

```bash
sudo docker pull ghcr.io/seeed-projects/recomputer-rk-cv/rk3572-yolo26-segment:latest
```

#### Step B · One-command run

Run one command at a time. `--net=host` serves the UI on port 8000. `--privileged` grants broad host device access. Use a trusted image on a trusted network.

**`yolo26n-seg`** (default)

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

## Video sources and downloads

`--video video/test.mp4` loops the bundled traffic clip. Replace this argument with one option below. `--variant` automatically selects the matching model files.

- `--camera_id -1` opens the upload UI without live preview. Choose **Local Video Analysis → Upload → Analyze → Download** to save the result MP4. Download before the container exits, or add `-v "$(pwd)/workspace:/app/workspace"` before the image name to persist files.
- `--camera_id 0` selects an available camera at `/dev/video0`. In Docker, insert `--device /dev/video0:/dev/video0` before the image name.
- `--rtsp 'rtsp://host/path'` opens a reachable stream.

<details><summary>Copy Docker commands for uploads and cameras</summary>

**Upload only**

```bash
sudo docker run --rm --name rk3572-yolo26-segment \
  --privileged --net=host \
  -e PYTHONUNBUFFERED=1 -e RKNN_LOG_LEVEL=0 \
  ghcr.io/seeed-projects/recomputer-rk-cv/rk3572-yolo26-segment:latest \
  python3 web_detection.py --variant yolo26n-seg --camera_id -1
```

**USB camera**

```bash
sudo docker run --rm --name rk3572-yolo26-segment \
  --privileged --net=host \
  -e PYTHONUNBUFFERED=1 -e RKNN_LOG_LEVEL=0 \
  --device /dev/video0:/dev/video0 \
  ghcr.io/seeed-projects/recomputer-rk-cv/rk3572-yolo26-segment:latest \
  python3 web_detection.py --variant yolo26n-seg --camera_id 0
```

</details>

To rename labels, preserve the line count and order in `model/coco_80_labels_list.txt`. Mount `-v "$(pwd)/class_config.txt:/app/class_config.txt:ro"` before the image name and append `--class_path /app/class_config.txt`. This only changes display names.

## API and troubleshooting

Run these checks in a second board terminal, from this project directory.

```bash
curl -fsS http://127.0.0.1:8000/api/health
curl -fsS -F file=@model/sample.jpg http://127.0.0.1:8000/api/predict
```

- `NPU_DEVICE_MISSING` or `NPU_NOT_FOUND` — check `ls -l /dev/rknpu3`, the board driver and device access. Run `doctor` again. `NATIVE_DEVICE_FOUND` confirms enumeration only.
- `Address already in use` — check `sudo ss -ltnp 'sport = :8000'`. Stop the previous demo. Native mode also accepts `--port 8001`.

See [conversion files](conversion/) and [model notices](NOTICE.md).
