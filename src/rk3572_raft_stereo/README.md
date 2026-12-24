# RAFT-Stereo · RK3572

English | [中文](README_zh.md)

Estimate disparity from a stereo image pair with one fixed iteration. Converting disparity to distance requires the calibrated focal length and baseline.

Default `raftstereo-eth3d-160x240` · RGB 2 × 240 × 160 · INT8 W8A8 · RKNN3 Lite 1.1.0 · `core_mask=0x1`

**RK3572 Web snapshots** · [raftstereo-eth3d-160x240](validation/preview-raftstereo-eth3d-160x240.jpg) · [raftstereo-middlebury-160x240](validation/preview-raftstereo-middlebury-160x240.jpg) · [raftstereo-sceneflow-160x240](validation/preview-raftstereo-sceneflow-160x240.jpg) · [raftstereo-realtime-160x240](validation/preview-raftstereo-realtime-160x240.jpg)

**RKNN3 Toolkit simulator previews** · [raftstereo-eth3d-160x240](validation/simulator/raftstereo-eth3d-160x240.jpg) · [raftstereo-middlebury-160x240](validation/simulator/raftstereo-middlebury-160x240.jpg) · [raftstereo-sceneflow-160x240](validation/simulator/raftstereo-sceneflow-160x240.jpg) · [raftstereo-realtime-160x240](validation/simulator/raftstereo-realtime-160x240.jpg)

## Run on the board

Use ARM64 Linux on RK3572 with the vendor driver and `/dev/rknpu3`. From the repository root, use the prepared Python 3.11 environment in `.venv`. For a fresh setup, see the [runtime guide](../../runtime/rk3572/README.md) for the Python setup.

```bash
cd src/rk3572_raft_stereo
sudo -H ../../.venv/bin/python ../../runtime/rk3572/runtime.py doctor
sudo -H ../../.venv/bin/python ../../runtime/rk3572/runtime.py python3 web_detection.py --variant raftstereo-eth3d-160x240
```

Open `http://<board-IP>:8000`. API docs are at `/docs`. Stop the current demo with **Ctrl+C** before switching variants or running a benchmark.

## Native RK3572 benchmarks

| Variant | Native checks | Warmup + timed | Runtime FPS | Pipeline FPS | Runtime P95 (ms) |
|---|---|---:|---:|---:|---:|
| `raftstereo-eth3d-160x240` | Benchmark + Web passed | 5 + 30 | 2.94 | 1.27 | 579.84 |
| `raftstereo-middlebury-160x240` | Benchmark + Web passed | 5 + 30 | 3.11 | 1.31 | 596.38 |
| `raftstereo-sceneflow-160x240` | Benchmark + Web passed | 5 + 30 | 3.14 | 1.33 | 526.36 |
| `raftstereo-realtime-160x240` | Benchmark + Web passed | 5 + 30 | 12.35 | 1.93 | 121.38 |

FPS counts pairs per second using `model/xt_left.jpg` and `model/xt_right.jpg`. The pipeline includes decoding, preprocessing, inference, postprocessing, rendering and JPEG encoding. HTTP and preview pacing are excluded.

See the [test report](../../docs/rk3572/ACCEPTANCE_zh.md) and [all measurements](../../docs/rk3572/RK3572_FPS.csv). Repeat from this project directory. The result goes to `workspace/`.

```bash
sudo -H ../../.venv/bin/python ../../runtime/rk3572/runtime.py python3 benchmark.py \
  --variant raftstereo-eth3d-160x240 --warmup 5 --frames 30 --output workspace/benchmark-raftstereo-eth3d-160x240.json
```

## Docker quick start

> The [RK3572 workflow](https://github.com/Seeed-Projects/reComputer-RK-CV/actions/workflows/docker-build-rk3572.yml) publishes the ARM64 image with the `latest` tag on successful builds from `main`.

#### Step A · Pull the image

```bash
sudo docker pull ghcr.io/seeed-projects/recomputer-rk-cv/rk3572-raft-stereo:latest
```

#### Step B · One-command run

Run one command at a time. `--net=host` serves the UI on port 8000. `--privileged` grants broad host device access. Use a trusted image on a trusted network.

**`raftstereo-eth3d-160x240`** (default)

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

## Stereo input

The page loads the sample pair automatically. Select synchronized, rectified images of equal size under **Left image** and **Right image**, then click **Estimate disparity**. This service accepts still pairs only. Video and live cameras are unsupported.

## API and troubleshooting

Run these checks in a second board terminal, from this project directory.

```bash
curl -fsS http://127.0.0.1:8000/api/health
curl -fsS http://127.0.0.1:8000/api/sample -o disparity.jpg
curl -fsS -F left=@model/xt_left.jpg -F right=@model/xt_right.jpg http://127.0.0.1:8000/api/predict
```

- `NPU_DEVICE_MISSING` or `NPU_NOT_FOUND` — check `ls -l /dev/rknpu3`, the board driver and device access. Run `doctor` again. `NATIVE_DEVICE_FOUND` confirms enumeration only.
- `Address already in use` — check `sudo ss -ltnp 'sport = :8000'`. Stop the previous demo. Native mode also accepts `--port 8001`.

See [conversion files](conversion/) and [model notices](NOTICE.md).
