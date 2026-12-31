# MobileNetV3 Small on RK3572

Top five ImageNet class IDs and probabilities. Use a Linux ARM64 RK3572 with the native NPU driver and Docker. The image uses RKNN3 Lite 1.1.0.

## Run

Supply your licensed RK3572 export in `./model/` before starting. The weights are distributed separately and no public download is configured. The service verifies `mobile.rknn`, `mobile.weight` against [project.json](project.json) before loading.

```sh
docker run --rm --device /dev/rknpu3 --device /dev/dma_heap/system -p 8000:8000 -v "$PWD/model:/app/model:ro" ghcr.io/seeed-projects/recomputer-rk-cv/rk3572-mobilenetv3:latest
```

Open [the web demo](http://localhost:8000) and upload `image.jpg`. The service also exposes [OpenAPI](http://localhost:8000/docs).

```sh
curl -f http://localhost:8000/api/health
curl -f -F file=@image.jpg http://localhost:8000/api/models/mobilenetv3/predict
```

## Build locally

Run `docker compose up --build` from this directory. The [Dockerfile](../../docker/rk3572/mobilenetv3.dockerfile) uses the shared RK3572 runtime. The GitHub Actions workflow builds on ARM64 and publishes both the commit tag and `latest`. Its import check runs without an NPU.
