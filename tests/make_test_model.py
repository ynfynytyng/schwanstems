#!/usr/bin/env python3
"""Builds a tiny stand-in for a separation network, with the same inputs and outputs as the real one.

  inputs   spec_real, spec_imag           [1, 2, bins, frames]
  outputs  out_spec_real, out_spec_imag   [1, stems, 2, bins, frames]

  gains   every stem is the input times a fixed gain (0.5, 0.3, 0.1): checks the chunking adds up.
  random  every stem is the input times a fixed random complex mask that differs per channel, bin
          and frame: any mix-up of axes or of real/imaginary parts changes the result.
"""
import argparse
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

p = argparse.ArgumentParser()
p.add_argument("output")
p.add_argument("--mode", choices=["gains", "random"], default="gains")
p.add_argument("--stems", type=int, default=3)
p.add_argument("--fft", type=int, default=512)
p.add_argument("--hop", type=int, default=128)
p.add_argument("--chunk", type=int, default=16384)
a = p.parse_args()

bins, frames = a.fft // 2 + 1, 1 + a.chunk // a.hop
shape = (1, a.stems, 2, bins, frames)

if a.mode == "gains":
    gains = np.array([0.5, 0.3, 0.1, 0.05, 0.03, 0.02, 0.01, 0.01][: a.stems], dtype=np.float32)
    m = np.broadcast_to(gains.reshape(1, -1, 1, 1, 1), shape).copy()
    n = np.zeros(shape, dtype=np.float32)
else:
    rng = np.random.default_rng(7)
    m = rng.uniform(-1, 1, shape).astype(np.float32)
    n = rng.uniform(-1, 1, shape).astype(np.float32)

nodes = [
    helper.make_node("Unsqueeze", ["spec_real", "axes"], ["re"]),
    helper.make_node("Unsqueeze", ["spec_imag", "axes"], ["im"]),
    helper.make_node("Mul", ["re", "M"], ["re_m"]),
    helper.make_node("Mul", ["im", "N"], ["im_n"]),
    helper.make_node("Sub", ["re_m", "im_n"], ["out_spec_real"]),
    helper.make_node("Mul", ["re", "N"], ["re_n"]),
    helper.make_node("Mul", ["im", "M"], ["im_m"]),
    helper.make_node("Add", ["re_n", "im_m"], ["out_spec_imag"]),
]

graph = helper.make_graph(
    nodes,
    "schwanstems_test",
    [helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 2, bins, frames]) for name in ("spec_real", "spec_imag")],
    [helper.make_tensor_value_info(name, TensorProto.FLOAT, list(shape)) for name in ("out_spec_real", "out_spec_imag")],
    [numpy_helper.from_array(m, "M"), numpy_helper.from_array(n, "N"), numpy_helper.from_array(np.array([1], dtype=np.int64), "axes")],
)

model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
model.ir_version = 9
onnx.checker.check_model(model)
onnx.save(model, a.output)
print(f"wrote {a.output}: {a.mode}, {a.stems} stems, {bins} bins, {frames} frames")
