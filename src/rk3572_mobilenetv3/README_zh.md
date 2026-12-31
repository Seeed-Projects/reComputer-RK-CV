# RK3572 · MobileNetV3 Small

需要带 NPU 驱动的 RK3572 和 Docker。请先将已获授权的模型文件放在当前目录的 model 文件夹中。文件列表为 `mobile.rknn`, `mobile.weight`。

```sh
docker run --rm --device /dev/rknpu3 --device /dev/dma_heap/system -p 8000:8000 -v "$PWD/model:/app/model:ro" ghcr.io/seeed-projects/recomputer-rk-cv/rk3572-mobilenetv3:latest
```

打开 [Web 页面](http://localhost:8000)，上传 `image.jpg`。查看 [接口文档](http://localhost:8000/docs) 或运行 `docker compose up --build` 在本地构建。
