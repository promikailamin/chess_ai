"""Export checkpoints to ONNX (FP32) and calibrate static INT8 models."""
import argparse
from pathlib import Path

import numpy as np
import torch
from onnxruntime.quantization import (CalibrationDataReader, QuantFormat, QuantType,
                                      quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process

from .data import SAMPLERS
from .models import NETS
from .synth import Themes


class Calib(CalibrationDataReader):
    def __init__(self, task, themes, n):
        rng = np.random.default_rng(77)
        self.it = iter([{"input": SAMPLERS[task](rng, themes)[0]} for _ in range(n)])

    def get_next(self):
        return next(self.it, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="models")
    ap.add_argument("--holdout", default="")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    themes = Themes([h for h in a.holdout.split(",") if h])
    for task, (cls, shape) in NETS.items():
        net = cls()
        net.load_state_dict(torch.load(f"{a.runs}/{task}.pt", map_location="cpu", weights_only=True))
        net.eval()
        fp32, prep, int8 = out / f"{task}.fp32.onnx", out / f"{task}.prep.onnx", out / f"{task}.int8.onnx"
        torch.onnx.export(net, torch.zeros(1, *shape), str(fp32), input_names=["input"],
                          output_names=["output"], opset_version=17, dynamo=False,
                          dynamic_axes={"input": {0: "n"}, "output": {0: "n"}})
        quant_pre_process(str(fp32), str(prep), skip_symbolic_shape=True)
        quantize_static(str(prep), str(int8), Calib(task, themes, 200 if task != "squares" else 64),
                        quant_format=QuantFormat.QDQ, per_channel=True,
                        activation_type=QuantType.QInt8, weight_type=QuantType.QInt8)
        prep.unlink()
        print(f"{task}: fp32 {fp32.stat().st_size / 1e6:.2f} MB -> int8 {int8.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
