ARG RK3572_BASE_IMAGE=ghcr.io/seeed-projects/recomputer-rk-cv/rk3572-runtime:1.1.0
FROM ${RK3572_BASE_IMAGE}
WORKDIR /app
RUN pip install --no-cache-dir --only-binary=:all: pillow==11.3.0 onnx==1.17.0
COPY . .
RUN sha256sum -c SHA256SUMS
EXPOSE 8000
HEALTHCHECK --start-period=180s --interval=30s --timeout=5s --retries=3 CMD ["python3","-c","import urllib.request; urllib.request.urlopen(\"http://127.0.0.1:8000/api/health\",timeout=3)"]
CMD ["python3", "web_detection.py"]
