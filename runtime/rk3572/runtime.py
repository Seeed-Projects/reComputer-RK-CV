"""RK3572 native launch and diagnostics. Does not install or change host drivers."""
import ctypes
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import runpy
import sys


ROOT = Path(__file__).resolve().parent
SDK = "1.1.0"
DEVICE = Path("/dev/rknpu3")
NATIVE = ROOT / "lib/librknn3_api_native.so"
API = ROOT / "lib/librknn3_api.so"


class Failure(RuntimeError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def log(event, **fields):
    print(json.dumps({"component": "rk3572-init", "event": event, **fields}),
          file=sys.stderr, flush=True)


def verify_assets():
    """Verify the pinned SDK artifacts even if running from a bare checkout."""
    try:
        entries = (ROOT / "ASSET_SHA256SUMS").read_text().splitlines()
        found = set()
        for line in entries:
            expected, relative = line.split("  ", 1)
            path = ROOT / relative
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise Failure("ASSET_CHECKSUM_FAILED", relative)
            found.add(path)
        if not {API, NATIVE} <= found or not any(p.suffix == ".whl" for p in found):
            raise Failure("ASSET_CHECKSUM_FAILED", "Incomplete SDK manifest")
    except (OSError, ValueError) as exc:
        raise Failure("ASSET_CHECKSUM_FAILED", str(exc)) from exc


def configure():
    """Pin Lite's library lookup to this process without modifying /usr/lib."""
    verify_assets()
    if sys.platform != "linux" or platform.machine().lower() not in ("arm64", "aarch64"):
        raise Failure("UNSUPPORTED_ARCHITECTURE", "Use Linux ARM64 on the RK3572.")
    try:
        lite = version("rknn3-toolkit-lite")
    except PackageNotFoundError as exc:
        raise Failure("LITE_NOT_INSTALLED", "Install the bundled Lite wheel in a Python 3.11 environment.") from exc
    if lite != SDK:
        raise Failure("SDK_MISMATCH", f"Expected RKNN3 Lite {SDK}, found {lite}.")
    try:
        from rknn3lite.api import rknn3_types
        # The SDK extension imports this list by reference. Mutate in place
        # before the first RKNN3Runtime object is created. Select native only,
        # even if a different RKNN3 backend is installed on the host.
        rknn3_types.LIBRKNN3RT_PATHS[:] = [str(NATIVE)]
        return ctypes.CDLL(str(NATIVE)), rknn3_types
    except (ImportError, OSError, AttributeError) as exc:
        raise Failure("RUNTIME_LOAD_FAILED", str(exc)) from exc


def probe():
    lib, types = configure()
    if not DEVICE.is_char_device():
        raise Failure("NPU_DEVICE_MISSING", "Expose /dev/rknpu3 or check the RK3572 kernel driver.")
    if not os.access(DEVICE, os.R_OK | os.W_OK):
        raise Failure("DEVICE_PERMISSION_DENIED", "Grant read/write access to /dev/rknpu3.")
    devices = types.RKNN3Devices()
    lib.rknn3_find_devices.argtypes = [ctypes.POINTER(types.RKNN3Devices)]
    lib.rknn3_find_devices.restype = ctypes.c_int
    rc = lib.rknn3_find_devices(ctypes.byref(devices))
    if rc or not devices.n_devices:
        raise Failure("NPU_NOT_FOUND", f"Native enumeration failed (rc={rc}). Check driver and device access.")
    dev = devices.devices[0]
    return {"device": str(DEVICE), "id": dev.id.decode(errors="replace"),
            "backend": dev.type.decode(errors="replace"), "devices": devices.n_devices,
            "library": str(NATIVE), "core_mask": "0x1"}


def main(args):
    doctor = not args or args == ["doctor"]
    try:
        log("CHECK_BEGIN", sdk=SDK, kernel=platform.release(), machine=platform.machine(),
            python=platform.python_version())
        info = probe()
    except Failure as exc:
        log("FAILED", code=exc.code, message=str(exc))
        return 1
    if doctor:
        log("NATIVE_DEVICE_FOUND", **info, inference_tested=False)
        return 0
    log("MODEL_START_READY", **info)
    # Preserve the configured Lite module in the executing Python process.
    # Match normal "python3 path/to/script.py" imports, cwd, argv and signals.
    if len(args) >= 2 and Path(args[0]).name in ("python", "python3", "python3.11") and args[1].endswith(".py"):
        sys.argv = args[1:]
        sys.path[0] = str(Path(args[1]).resolve().parent)
        runpy.run_path(args[1], run_name="__main__")
        return 0
    os.execvp(args[0], args)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
