# RK3572 native RKNN3 runtime

Use this directory on an RK3572 board running ARM64 Linux with the vendor
NPU driver and Python 3.11. Run these commands from the repository root.

## Native setup

```bash
RUNTIME="$PWD/runtime/rk3572"
python3.11 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r "$RUNTIME/requirements.txt" "$RUNTIME"/rknn3-toolkit-lite-packages/*.whl
sudo -H "$VIRTUAL_ENV/bin/python" "$RUNTIME/runtime.py" doctor
```

`NATIVE_DEVICE_FOUND` confirms that the bundled libraries and Lite package
match the expected release, the process has access to `/dev/rknpu3`, and
the native runtime can enumerate the NPU. The check runs no model and never
loads kernel modules, starts services, writes firmware or changes host libraries.

Run an application from its own directory using the same Python environment.
For example, to start YOLO26n with its bundled video:

```bash
cd src/rk3572_yolo26
sudo -H "$VIRTUAL_ENV/bin/python" "$RUNTIME/runtime.py" python3 web_detection.py \
  --variant yolo26n --model_path model/yolo26n.rknn \
  --weight_path model/yolo26n.weight --video video/test.mp4
```

The launcher selects the bundled native backend in this Python process.
It preserves application arguments, working directory and exit status.
`MODEL_START_READY` indicates the runtime is ready to start the script.
Use the application's output and health endpoint to confirm model startup.

For direct use in Python, import `configure` from this directory's `runtime.py`
and call it before creating any Lite object. Compile models for `rk3572`
with one core and initialize Lite with `target="rk3572", core_mask=0x1`.
Use the matching `.rknn` and `.weight` files.

The example uses sudo because some vendor images restrict /dev/rknpu3 to root.
When the account already has device access, omit sudo -H. Keep the system Python unchanged.
If Python 3.11 is unavailable, an installed uv can create the same environment outside
the system package manager. Run from the repository root.

```bash
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python -r runtime/rk3572/requirements.txt runtime/rk3572/rknn3-toolkit-lite-packages/*.whl
sudo -H .venv/bin/python runtime/rk3572/runtime.py doctor
```

## Diagnostics

| Event or error | Action |
|---|---|
| `UNSUPPORTED_ARCHITECTURE` | Run on the ARM64 Linux board. |
| `ASSET_CHECKSUM_FAILED` | Restore the named artifact and check that Git LFS pointers were resolved. |
| `LITE_NOT_INSTALLED`, `SDK_MISMATCH` | Activate the intended Python environment and reinstall the bundled wheel. |
| `RUNTIME_LOAD_FAILED` | Review the loader error and check native library dependencies with `ldd "$RUNTIME/lib/librknn3_api_native.so"`. |
| `NPU_DEVICE_MISSING` | Check `ls -l /dev/rknpu3` on the host, its vendor kernel and the container's device access. |
| `DEVICE_PERMISSION_DENIED`, `NPU_NOT_FOUND` | Check node ownership, container access and kernel logs. Re-run the diagnostic as the user that runs inference. |

## Container integration

Use `runtime/rk3572` as the build context for `docker/rk3572/runtime.dockerfile`.
Derived model images inherit the entrypoint. Set their command to
`["python3", "web_detection.py", ...]` and work directory to `/app`.
Passing `doctor` instead of a model command runs only the diagnostic.
The standard library links created in the image are internal to the container.
Host IPC, PCIe management, host kernel headers and external proxy services
are unnecessary for the integrated NPU.

## Provenance

The two Linux aarch64 libraries and CPython 3.11 wheel are unmodified files
from Rockchip RKNN3 SDK 1.1.0, directories `rknn3-runtime/rknn3-api/Linux/aarch64`
and `rknn3-toolkit/rknn3-toolkit-lite/packages`. Both upstream packages include
the same license, reproduced in [LICENSE.rknn3-runtime](LICENSE.rknn3-runtime).
The artifact checksums are recorded in [ASSET_SHA256SUMS](ASSET_SHA256SUMS).
