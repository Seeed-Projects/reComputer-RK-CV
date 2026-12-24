Web layout and API conventions follow Seeed-Projects/reComputer-RK-CV.

Task decoding and model export follow airockchip/rknn3-model-zoo at 7f8c7d848448fa14cf16ba359ca98405c8bb94b5, examples/RAFT-Stereo. See LICENSE.model-zoo. Original model licenses apply. See conversion/README.md for model sources.

The shared native runtime uses Rockchip RKNN3 Lite and ARM64 runtime libraries from SDK 1.1.0. See runtime/rk3572 for notices.

The bundled .rknn models were converted with RKNN3 Toolkit 1.1.0, W8A8, quantization enabled, without manually assigned W16A16 subgraphs. External floating-point inputs/intermediates or compiler-managed floating-point operators are not a claim of an integer-only graph.

The stereo example uses the official xt_left.jpg and xt_right.jpg image pair.
