"""Host-only tests for launch policy. These never access the board."""
import contextlib
import io
import json
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

import runtime


class RuntimeTests(unittest.TestCase):
    def test_sdk_artifacts(self):
        runtime.verify_assets()

    def test_excludes_host_libraries_in_place(self):
        original = ["/usr/lib/librknn3_api.so", "/usr/lib/librknn3_api_rkcp.so"]
        api = types.ModuleType("rknn3lite.api")
        api.rknn3_types = types.SimpleNamespace(LIBRKNN3RT_PATHS=original)
        with patch.dict(sys.modules, {"rknn3lite.api": api}), \
             patch.object(runtime.sys, "platform", "linux"), \
             patch.object(runtime.platform, "machine", return_value="aarch64"), \
             patch.object(runtime, "version", return_value=runtime.SDK), \
             patch.object(runtime.ctypes, "CDLL"):
            runtime.configure()
        self.assertEqual(original, [str(runtime.NATIVE)])

    def test_missing_device_never_launches_model(self):
        output = io.StringIO()
        with patch.object(runtime, "configure", return_value=(None, None)), \
             patch.object(Path, "is_char_device", return_value=False), \
             patch.object(runtime.runpy, "run_path") as run, \
             contextlib.redirect_stderr(output):
            self.assertNotEqual(runtime.main(["python3", "web_detection.py"]), 0)
        run.assert_not_called()
        self.assertEqual(json.loads(output.getvalue().splitlines()[-1])["code"], "NPU_DEVICE_MISSING")

    def test_doctor_does_not_claim_inference(self):
        output = io.StringIO()
        with patch.object(runtime, "probe", return_value={"devices": 1}), \
             contextlib.redirect_stderr(output):
            self.assertEqual(runtime.main(["doctor"]), 0)
        event = json.loads(output.getvalue().splitlines()[-1])
        self.assertEqual(event["event"], "NATIVE_DEVICE_FOUND")
        self.assertFalse(event["inference_tested"])

    def test_python_launch_preserves_arguments_and_exit_status(self):
        def application(path, run_name):
            self.assertEqual(run_name, "__main__")
            self.assertEqual(sys.argv, ["web_detection.py", "--variant", "yolo26n"])
            self.assertEqual(sys.path[0], str(Path.cwd()))
            raise SystemExit(17)

        with patch.object(runtime, "probe", return_value={}), \
             patch.object(runtime.runpy, "run_path", side_effect=application), \
             patch.object(sys, "argv", []), patch.object(sys, "path", list(sys.path)), \
             contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as stop:
            runtime.main(["python3", "web_detection.py", "--variant", "yolo26n"])
        self.assertEqual(stop.exception.code, 17)


if __name__ == "__main__":
    unittest.main()
