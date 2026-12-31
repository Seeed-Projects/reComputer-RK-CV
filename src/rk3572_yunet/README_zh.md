# RK3572 · YuNet

需要带 NPU 驱动的 RK3572 和 Docker。首次启动会从 Hugging Face 下载并校验模型。文件列表为 `yunet.rknn`, `yunet.weight`。

```sh
docker run --rm --device /dev/rknpu3 --device /dev/dma_heap/system -p 8000:8000 -v yunet-models:/app/model ghcr.io/seeed-projects/recomputer-rk-cv/rk3572-yunet:latest
```

打开 [Web 页面](http://localhost:8000)，上传 `image.jpg`。查看 [接口文档](http://localhost:8000/docs) 或运行 `docker compose up --build` 在本地构建。
