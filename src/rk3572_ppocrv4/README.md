# PP-OCRv4 on RK3572

Chinese and English text regions and transcripts. Use a Linux ARM64 RK3572 with the native NPU driver and Docker. The image uses RKNN3 Lite 1.1.0.

## Run

On first start the service downloads the [pinned Hugging Face export](https://huggingface.co/HanzoHuang/PP-OCRv4-zh-en-RKNN3/tree/c528bf1422cb9d934574d701aa5803a55f8d1006/RK3572/nonquantized) and caches it in a Docker volume. The first start also reads the 6,623-character alphabet from the hash-checked RapidOCR recognizer on ModelScope. Only the text table is retained. The service verifies `det.rknn`, `det.weight`, `rec.rknn`, `rec.weight` against [project.json](project.json) before loading.

```sh
docker run --rm --device /dev/rknpu3 --device /dev/dma_heap/system -p 8000:8000 -v ppocrv4-models:/app/model ghcr.io/seeed-projects/recomputer-rk-cv/rk3572-ppocrv4:latest
```

Open [the web demo](http://localhost:8000) and upload `image.jpg`. The service also exposes [OpenAPI](http://localhost:8000/docs).

```sh
curl -f http://localhost:8000/api/health
curl -f -F file=@image.jpg http://localhost:8000/api/models/ppocrv4/predict
```

## Build locally

Run `docker compose up --build` from this directory. The [Dockerfile](../../docker/rk3572/ppocrv4.dockerfile) uses the shared RK3572 runtime. The GitHub Actions workflow builds on ARM64 and publishes both the commit tag and `latest`. Its import check runs without an NPU.
