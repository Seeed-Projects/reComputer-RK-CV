# YuNet on RK3572

Face boxes and five landmarks. Use a Linux ARM64 RK3572 with the native NPU driver and Docker. The image uses RKNN3 Lite 1.1.0.

## Run

On first start the service downloads the [pinned Hugging Face export](https://huggingface.co/HanzoHuang/YuNet-2023mar-RKNN3/tree/56140b3a265797f84b2dc3e0f954de752bb61f48/RK3572/fp16) and caches it in a Docker volume. The service verifies `yunet.rknn`, `yunet.weight` against [project.json](project.json) before loading.

```sh
docker run --rm --device /dev/rknpu3 --device /dev/dma_heap/system -p 8000:8000 -v yunet-models:/app/model ghcr.io/seeed-projects/recomputer-rk-cv/rk3572-yunet:latest
```

Open [the web demo](http://localhost:8000) and upload `image.jpg`. The service also exposes [OpenAPI](http://localhost:8000/docs).

```sh
curl -f http://localhost:8000/api/health
curl -f -F file=@image.jpg http://localhost:8000/api/models/yunet/predict
```

## Build locally

Run `docker compose up --build` from this directory. The [Dockerfile](../../docker/rk3572/yunet.dockerfile) uses the shared RK3572 runtime. The GitHub Actions workflow builds on ARM64 and publishes both the commit tag and `latest`. Its import check runs without an NPU.
