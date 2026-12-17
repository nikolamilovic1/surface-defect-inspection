"""Run the model on physical Qualcomm devices through Qualcomm AI Hub (free account).

    pip install qai-hub==0.61.0
    qai-hub configure --api_token <token>        # the token is in your AI Hub account settings
    python -m sdi.qualcomm --list-devices
    python -m sdi.qualcomm --onnx runs/unet-r18/model.onnx --out runs/unet-r18/edge --min-peak 0.97 \
        --devices "Dragonwing RB3 Gen 2 Vision Kit" "Dragonwing IQ-9075 EVK" "Samsung Galaxy S24 (Family)"

The ONNX model is quantized to INT8 in the cloud (calibrated on training images, half of them
defective), compiled for each device in float and INT8, and run on a physical device with a
stratified sample of test images. Each run reports the on-device latency, which compute units
(NPU, GPU, CPU) ran the layers, the same accuracy and millimetre metrics as the local benchmark,
and how closely the device's masks match the local FP32 model on the same images.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from sdi.data import index_split, load_pair, normalize, pad, train_val_split
from sdi.edge import calibration_images, ort_runner, predict_with
from sdi.measure import predicted_mask


def stratified_test_sample(data: str | Path, n: int, seed: int = 0):
    """`n` test images, half of them defective; the same images on every run."""
    test = index_split(Path(data) / "test")
    rng = np.random.default_rng(seed)
    picked = []
    for group, k in (([s for s in test if s.defective], n // 2), ([s for s in test if not s.defective], n - n // 2)):
        picked += [group[i] for i in sorted(rng.choice(len(group), min(k, len(group)), replace=False))]
    return picked


def to_results(outputs: list[np.ndarray], samples) -> list[tuple[np.ndarray, np.ndarray]]:
    """Device logits -> (probability, mask) pairs cropped to each image, as `sdi.edge.predict_with` returns."""
    results = []
    for logits, sample in zip(outputs, samples, strict=True):
        mask = load_pair(sample)[1]
        logits = np.squeeze(np.asarray(logits, dtype=np.float32))  # (1, 1, H, W) or (1, H, W, 1) -> (H, W)
        prob = 1 / (1 + np.exp(-logits[: mask.shape[0], : mask.shape[1]]))
        results.append((prob, mask))
    return results


def agreement(results, reference, threshold: float = 0.5, min_peak: float = 0.0) -> float:
    """Dice between two models' masks over the same images: 1.0 means identical predictions."""
    inter = total = 0
    for (a, _), (b, _) in zip(results, reference, strict=True):
        a, b = predicted_mask(a, threshold, min_peak) > 0, predicted_mask(b, threshold, min_peak) > 0
        inter += int((a & b).sum())
        total += int(a.sum() + b.sum())
    return 1.0 if total == 0 else 2 * inter / total


def compute_units(profile: dict) -> dict[str, int]:
    """How many layers ran on each compute unit (NPU, GPU, CPU)."""
    return dict(Counter(layer["compute_unit"] for layer in profile.get("execution_detail", [])))


def latency(profile: dict) -> dict:
    """On-device latency as `sdi.edge` reports it: median and 95th percentile over AI Hub's timed runs
    (microseconds in the profile), next to the single estimate the AI Hub job page shows."""
    summary = profile["execution_summary"]
    estimate = summary["estimated_inference_time"] / 1000
    times = [t / 1000 for t in summary.get("all_inference_times") or []] or [estimate]
    p50 = float(np.percentile(times, 50))
    return {
        "p50_ms": round(p50, 2),
        "p95_ms": round(float(np.percentile(times, 95)), 2),
        "images_per_s": round(1000 / p50, 1),
        "timed_runs": len(times),
        "ai_hub_estimate_ms": round(estimate, 2),
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list-devices", action="store_true", help="print the devices AI Hub offers and exit")
    parser.add_argument("--onnx", help="FP32 model from `python -m sdi.edge export`")
    parser.add_argument("--devices", nargs="+", default=[])
    parser.add_argument("--data", default="data/KolektorSDD2")
    parser.add_argument("--out", default="runs/unet-r18/edge")
    parser.add_argument("--precisions", nargs="+", default=["float", "int8"], choices=["float", "int8"])
    parser.add_argument("--runtime", default="tflite", help="AI Hub target runtime, e.g. tflite, qnn_dlc, onnx")
    parser.add_argument("--calibration", type=int, default=64, help="training images for INT8 calibration")
    parser.add_argument("--test-images", type=int, default=40, help="test images to run on each device")
    parser.add_argument("--threshold", type=float, default=0.5, help="outline threshold, as in test_metrics.json")
    parser.add_argument("--min-peak", type=float, default=0.0, help="region confidence `sdi.evaluate` chose (test_metrics.json)")
    args = parser.parse_args(argv)

    import qai_hub as hub

    if args.list_devices:
        for name in sorted({device.name for device in hub.get_devices()}):
            print(name)
        return
    if not args.onnx or not args.devices:
        parser.error("--onnx and --devices are required")

    from sdi.report import DEFAULT_MM_PER_PX, grade_thresholds, per_image_records, summarize

    train, _ = train_val_split(index_split(Path(args.data) / "train"))
    thresholds = grade_thresholds([load_pair(s)[1] for s in train if s.defective], DEFAULT_MM_PER_PX)

    def score(results) -> dict:
        return summarize(per_image_records(results, DEFAULT_MM_PER_PX, args.threshold, 10, thresholds, args.min_peak))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []

    def save(row: dict) -> None:
        """Write the file after every row, so a failure later in the run keeps what is done."""
        rows.append(row)
        (out / "qualcomm.json").write_text(json.dumps(rows, indent=2))
        print(json.dumps(row), flush=True)

    samples = stratified_test_sample(args.data, args.test_images)
    reference = predict_with(ort_runner(args.onnx), samples)
    save({"device": "local reference (ONNX Runtime, CPU)", "precision": "FP32", "images": len(samples), **score(reference)})

    models = {}
    source = hub.upload_model(args.onnx)
    if "float" in args.precisions:
        models["float"] = source
    if "int8" in args.precisions:
        job = hub.submit_quantize_job(
            source,
            calibration_data={"image": calibration_images(args.data, args.calibration)},
            weights_dtype=hub.QuantizeDtype.INT8,
            activations_dtype=hub.QuantizeDtype.INT8,
            name="defect-unet-int8",
        )
        models["INT8"] = job.get_target_model()
        if models["INT8"] is None:
            raise SystemExit(f"Quantize job failed: {job.url}")
    dataset = hub.upload_dataset({"image": [normalize(pad(load_pair(s)[0]))[None] for s in samples]})

    # Submit every compile job first: they run in parallel in the cloud. A device that fails at any
    # step gets an error row with the job's link, and the other devices go on.
    compiles = {}
    for device in args.devices:
        for precision, model in models.items():
            try:
                compiles[(device, precision)] = hub.submit_compile_job(
                    model, device=hub.Device(device), name=f"defect-unet-{precision}", options=f"--target_runtime {args.runtime}"
                )
            except Exception as error:
                save({"device": device, "precision": precision, "error": f"compile not submitted: {error}"})
    inferences = {}
    for (device, precision), job in compiles.items():
        try:
            target = job.get_target_model()
            if target is None:
                save({"device": device, "precision": precision, "error": f"compile failed: {job.url}"})
                continue
            inference = hub.submit_inference_job(
                target, device=hub.Device(device), inputs=dataset, profile=True, name=f"defect-unet-{precision}"
            )
            inferences[(device, precision)] = (job, inference)
        except Exception as error:
            save({"device": device, "precision": precision, "error": f"{error} ({job.url})"})

    for (device, precision), (compile_job, job) in inferences.items():
        try:
            profile = job.download_profile()
            outputs = job.download_output_data()
            if not profile or not outputs:
                save({"device": device, "precision": precision, "error": f"inference failed: {job.url}"})
                continue
            results = to_results(next(iter(outputs.values())), samples)
            save(
                {
                    "device": device,
                    "precision": precision,
                    "runtime": args.runtime,
                    "images": len(samples),
                    **latency(profile),
                    "compute_units": compute_units(profile),
                    "agreement_with_fp32": round(agreement(results, reference, args.threshold, args.min_peak), 4),
                    **score(results),
                    "compile_job": compile_job.url,
                    "inference_job": job.url,
                }
            )
        except Exception as error:
            save({"device": device, "precision": precision, "error": f"{error} ({job.url})"})
    print(out / "qualcomm.json")


if __name__ == "__main__":
    main()
