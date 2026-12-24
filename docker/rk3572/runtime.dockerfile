FROM python:3.11-slim-bookworm
WORKDIR /opt/rk3572-runtime
ENV PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1 RKNN_LOG_LEVEL=0 \
    LD_LIBRARY_PATH=/opt/rk3572-runtime/lib:/usr/lib
ARG PIP_INDEX_URL=https://pypi.org/simple
ARG APT_MIRROR=http://deb.debian.org
RUN sed -i "s|http://deb.debian.org|${APT_MIRROR}|g" /etc/apt/sources.list.d/debian.sources \
    && apt-get update && apt-get install -y --no-install-recommends \
       libglib2.0-0 libgomp1 ffmpeg \
    && rm -rf /var/lib/apt/lists/*
COPY . .
RUN sha256sum -c ASSET_SHA256SUMS \
    && pip install --no-cache-dir --index-url "$PIP_INDEX_URL" \
       -r requirements.txt rknn3-toolkit-lite-packages/*.whl \
    && ln -s /opt/rk3572-runtime/lib/librknn3_api.so /usr/lib/librknn3_api.so \
    && ln -s /opt/rk3572-runtime/lib/librknn3_api_native.so /usr/lib/librknn3_api_native.so
LABEL org.opencontainers.image.title="RK3572 native RKNN3 runtime" \
      io.seeed.rk3572.sdk="1.1.0"
WORKDIR /app
ENTRYPOINT ["python3", "/opt/rk3572-runtime/runtime.py"]
CMD ["doctor"]
