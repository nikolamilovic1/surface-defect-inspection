"""Edge deployment: export to ONNX, quantize to INT8, run with ONNX Runtime or OpenVINO, time it.

    python -m sdi.edge export --checkpoint runs/unet-r18/model.pt --out runs/unet-r18/model.onnx
    python -m sdi.edge quantize --onnx runs/unet-r18/model.onnx --data data/KolektorSDD2 --out runs/unet-r18/model_int8.xml
    python -m sdi.edge benchmark --onnx runs/unet-r18/model.onnx --int8 runs/unet-r18/model_int8.xml --out runs/unet-r18/edge

Every configuration (runtime x device x precision) is timed on single images, as an inspection
station sees them, and evaluated on the whole test set with the same metrics as the PyTorch
model, so a faster configuration has to show it still measures the same millimetres.

`benchmark` needs neither PyTorch nor NNCF, so it also runs in the OpenVINO container that can
reach the integrated GPU and the NPU (see edge/Dockerfile).
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from sdi.data import INPUT_HEIGHT, INPUT_WIDTH, index_split, load_pair, normalize, pad, train_val_split

Runner = Callable[[np.ndarray], np.ndarray]  # (1, 3, H, W) float32 -> (1, 1, H, W) logits


def export_onnx(checkpoint: str | Path, out: str | Path, opset: int = 18) -> Path:
    """Export with a fixed 1 x 3 x 672 x 256 input: NPUs and most edge compilers need static shapes."""
    import torch

    from sdi.model import build_model

    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = build_model(ckpt["config"]["architecture"], ckpt["config"]["encoder"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, 3, INPUT_HEIGHT, INPUT_WIDTH)
    torch.onnx.export(model, (dummy,), str(out), input_names=["image"], output_names=["logits"], opset_version=opset, dynamo=False)
    return out


def ort_runner(onnx_path: str | Path, threads: int = 0) -> Runner:
    import onnxruntime as ort

    options = ort.SessionOptions()
    if threads:
        options.intra_op_num_threads = threads
    session = ort.InferenceSession(str(onnx_path), options, providers=["CPUExecutionProvider"])
    return lambda x: session.run(None, {"image": x})[0]


def openvino_runner(model_path: str | Path, device: str = "CPU", precision: str = "f32") -> Runner:
    """OpenVINO on CPU, GPU or NPU. `precision` is the inference precision hint for float models;
    an INT8 model (from `quantize_int8`) runs its quantized layers in INT8 whatever the hint."""
    import openvino as ov

    core = ov.Core()
    config = {"PERFORMANCE_HINT": "LATENCY"}
    if device in ("CPU", "GPU"):
        config["INFERENCE_PRECISION_HINT"] = precision
    compiled = core.compile_model(str(model_path), device, config)
    request = compiled.create_infer_request()

    def run(x: np.ndarray) -> np.ndarray:
        return request.infer({0: x})[0]

    # What the device really runs float layers in: a CPU without FP16 support may ignore the hint.
    try:
        hint = compiled.get_property("INFERENCE_PRECISION_HINT")
        run.precision = hint.get_type_name() if hasattr(hint, "get_type_name") else str(hint)
    except Exception:
        run.precision = None
    return run


def calibration_images(data: str | Path, n: int = 128, seed: int = 0) -> list[np.ndarray]:
    """Training images for INT8 calibration, half of them defective, so the activation ranges cover defects."""
    train, _ = train_val_split(index_split(Path(data) / "train"), seed=seed)
    rng = np.random.default_rng(seed)
    defective = [s for s in train if s.defective]
    clean = [s for s in train if not s.defective]
    picked = list(rng.choice(defective, min(n // 2, len(defective)), replace=False)) + list(
        rng.choice(clean, min(n - n // 2, len(clean)), replace=False)
    )
    return [normalize(pad(load_pair(s)[0]))[None] for s in picked]


def quantize_int8(onnx_path: str | Path, images: list[np.ndarray], out: str | Path) -> Path:
    """Post-training INT8 quantization with NNCF: weights and activations, calibrated on `images`."""
    import nncf
    import openvino as ov

    model = ov.Core().read_model(str(onnx_path))
    quantized = nncf.quantize(model, nncf.Dataset(images), subset_size=len(images))
    out = Path(out)
    ov.save_model(quantized, str(out))
    return out


@dataclass
class Timing:
    p50_ms: float
    p95_ms: float
    images_per_s: float


def time_runner(run: Runner, warmup: int = 10, repeats: int = 100) -> Timing:
    """Latency of one image at a time, after a warm-up, as an inspection station would call it."""
    x = np.random.default_rng(0).standard_normal((1, 3, INPUT_HEIGHT, INPUT_WIDTH)).astype(np.float32)
    for _ in range(warmup):
        run(x)
    times = []
    for _ in range(repeats):
        started = time.perf_counter()
        run(x)
        times.append((time.perf_counter() - started) * 1000)
    p50 = float(np.percentile(times, 50))
    return Timing(round(p50, 2), round(float(np.percentile(times, 95)), 2), round(1000 / p50, 1))


def predict_with(run: Runner, samples) -> list[tuple[np.ndarray, np.ndarray]]:
    """(probability, mask) per sample, like `sdi.train.predict`, but through an edge runtime."""
    results = []
    for sample in samples:
        image, mask = load_pair(sample)
        logits = run(normalize(pad(image))[None].astype(np.float32))[0, 0]
        prob = 1 / (1 + np.exp(-logits[: mask.shape[0], : mask.shape[1]]))
        results.append((prob, mask))
    return results


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    export = sub.add_parser("export", help="PyTorch checkpoint -> ONNX")
    export.add_argument("--checkpoint", required=True)
    export.add_argument("--out", required=True)
    quantize = sub.add_parser("quantize", help="ONNX -> OpenVINO INT8, calibrated on training images")
    quantize.add_argument("--onnx", required=True)
    quantize.add_argument("--data", default="data/KolektorSDD2")
    quantize.add_argument("--out", required=True)
    bench = sub.add_parser("benchmark", help="time and evaluate every runtime, device and precision")
    bench.add_argument("--onnx", required=True)
    bench.add_argument("--int8", help="INT8 OpenVINO model from `quantize`")
    bench.add_argument("--data", default="data/KolektorSDD2")
    bench.add_argument("--out", required=True)
    bench.add_argument("--runtimes", nargs="+", default=["onnxruntime", "openvino"], choices=["onnxruntime", "openvino"])
    bench.add_argument("--devices", nargs="+", default=None, help="OpenVINO devices (default: all available)")
    bench.add_argument("--name", default="edge_benchmark", help="file name of the results")
    bench.add_argument("--limit", type=int, default=0, help="evaluate on the first N test images only")
    bench.add_argument("--threshold", type=float, default=0.5, help="outline threshold, as in test_metrics.json")
    bench.add_argument("--min-peak", type=float, default=0.0, help="region confidence `sdi.evaluate` chose (test_metrics.json)")
    args = parser.parse_args(argv)

    if args.command == "export":
        print(export_onnx(args.checkpoint, args.out))
        return
    if args.command == "quantize":
        print(quantize_int8(args.onnx, calibration_images(args.data), args.out))
        return

    from sdi.report import DEFAULT_MM_PER_PX, grade_thresholds, per_image_records, summarize

    configs: list[tuple[str, str, str, Callable[[], Runner]]] = []
    if "onnxruntime" in args.runtimes:
        configs.append(("onnxruntime", "CPU", "FP32", lambda: ort_runner(args.onnx)))
    if "openvino" in args.runtimes:
        import openvino as ov

        for device in args.devices or ov.Core().available_devices:
            configs.append(("openvino", device, "FP32" if device != "NPU" else "FP16", lambda d=device: openvino_runner(args.onnx, d, "f32")))
            if device != "NPU":  # the NPU runs float models in FP16 anyway
                configs.append(("openvino", device, "FP16", lambda d=device: openvino_runner(args.onnx, d, "f16")))
            if args.int8:
                configs.append(("openvino", device, "INT8", lambda d=device: openvino_runner(args.int8, d)))

    train, _ = train_val_split(index_split(Path(args.data) / "train"))
    thresholds = grade_thresholds([load_pair(s)[1] for s in train if s.defective], DEFAULT_MM_PER_PX)
    test = index_split(Path(args.data) / "test")
    test = test[: args.limit] if args.limit else test
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for runtime, device, precision, make in configs:
        try:
            run = make()
        except Exception as exc:  # a device or precision that does not compile is a result too
            rows.append({"runtime": runtime, "device": device, "precision": precision, "error": str(exc)[:200]})
            print(json.dumps(rows[-1]), flush=True)
            continue
        timing = time_runner(run)
        metrics = summarize(per_image_records(predict_with(run, test), DEFAULT_MM_PER_PX, args.threshold, 10, thresholds, args.min_peak))
        rows.append(
            {"runtime": runtime, "device": device, "precision": precision, "float_precision": getattr(run, "precision", None), **vars(timing), **metrics}
        )
        print(json.dumps(rows[-1]), flush=True)
    (out / f"{args.name}.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
