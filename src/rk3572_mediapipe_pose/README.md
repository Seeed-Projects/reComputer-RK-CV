# MediaPipe Pose on RK3572

33 landmarks for one centered person. Use a Linux ARM64 RK3572 with the native NPU driver and Docker. The image uses RKNN3 Lite 1.1.0.

## Run

On first start the service downloads the [pinned Hugging Face export](https://huggingface.co/HanzoHuang/MediaPipe-Pose-2023mar-RKNN3/tree/c6915e44b477012d637d91ebd3992381ad2fcc86/RK3572/nonquantized) and caches it in a Docker volume. The service verifies `pose.rknn`, `pose.weight` against [project.json](project.json) before loading.

```sh
docker run --rm --device /dev/rknpu3 --device /dev/dma_heap/system -p 8000:8000 -v mediapipe-pose-models:/app/model ghcr.io/seeed-projects/recomputer-rk-cv/rk3572-mediapipe-pose:latest
```

Open [the web demo](http://localhost:8000) and upload `image.jpg`. The service also exposes [OpenAPI](http://localhost:8000/docs).

```sh
curl -f http://localhost:8000/api/health
curl -f -F file=@image.jpg http://localhost:8000/api/models/mediapipe-pose/predict
```

## Build locally

Run `docker compose up --build` from this directory. The [Dockerfile](../../docker/rk3572/mediapipe-pose.dockerfile) uses the shared RK3572 runtime. The GitHub Actions workflow builds on ARM64 and publishes both the commit tag and `latest`. Its import check runs without an NPU.
